"""AWS Lambda Function URL entrypoint for CloudFront `/api/*`.

Serves real AMI Meeting Corpus audio/diarization timelines, unified GPU + Bedrock
benchmark metrics, and LIVE AWS Bedrock structured extraction + calibrated LLM-as-Judge
scoring via `/api/analyze`. Protected by the attached `portfolio-bedrock-rate-limiter:2`
Lambda Layer.
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Any

import boto3

from conv_intel.bedrock_extractor import (
    BASELINE_MODEL_ID,
    JUDGE_MODEL_ID,
    PRODUCTION_MODEL_ID,
    BedrockMeetingExtractor,
)
from conv_intel.corpus import load_ami_meetings, load_benchmark_results
from conv_intel.diarization import (
    format_diarized_transcript,
    format_raw_transcript,
    parse_custom_transcript,
)
from conv_intel.schemas import AnalyzeRequest, AnalyzeResponse, TtsRequest

_MEETINGS = load_ami_meetings()
_BENCHMARK = load_benchmark_results()
_EXTRACTOR = BedrockMeetingExtractor()
_POLLY_CLIENT: Any = None


def _synthesize_polly_mp3(text: str, voice_id: str) -> tuple[bytes, float]:
    global _POLLY_CLIENT
    t0 = time.perf_counter()
    if os.getenv("CONV_INTEL_OFFLINE", "0") == "1":
        # Minimal valid ID3/MP3 frame stub for offline unit tests
        return b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00" + b"\x00" * 64, 1.0
    if _POLLY_CLIENT is None:
        _POLLY_CLIENT = boto3.client("polly", region_name=os.getenv("AWS_REGION", "us-west-2"))
    resp = _POLLY_CLIENT.synthesize_speech(
        Text=text[:900],
        OutputFormat="mp3",
        VoiceId=voice_id,
        Engine="neural",
    )
    audio_bytes = resp["AudioStream"].read()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return audio_bytes, latency_ms


def _json_response(status: int, payload: Any) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Cache-Control": "no-store",
        },
        "body": json.dumps(payload),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded") and raw:
        raw = base64.b64decode(raw).decode("utf-8")
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    path = (
        http_ctx.get("path")
        or event.get("rawPath")
        or event.get("path")
        or "/api/health"
    ).rstrip("/")

    if method == "OPTIONS":
        return _json_response(200, {"ok": True})

    if path == "/api/health" and method == "GET":
        return _json_response(
            200,
            {
                "status": "ok",
                "service": "conversation-intelligence-ami",
                "version": "1.0.0",
                "runtime": "aws_lambda_function_url",
                "aws_region": os.getenv("AWS_REGION", "us-west-2"),
                "baseline_model_id": BASELINE_MODEL_ID,
                "production_model_id": PRODUCTION_MODEL_ID,
                "judge_model_id": JUDGE_MODEL_ID,
                "rate_limiter_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
                "ami_meetings_loaded": len(_MEETINGS),
            },
        )

    if path == "/api/benchmark" and method == "GET":
        if not _BENCHMARK:
            return _json_response(404, {"error": "Benchmark data unavailable"})
        return _json_response(200, _BENCHMARK)

    if path == "/api/meetings" and method == "GET":
        items = [
            {
                "meeting_id": m["meeting_id"],
                "window_duration_sec": m["window_duration_sec"],
                "num_speakers": m["num_speakers"],
                "num_turns": m["num_turns"],
                "num_overlap_intervals": m["num_overlap_intervals"],
                "speaker_labels": list(m.get("speaker_map", {}).values()),
            }
            for m in _MEETINGS.values()
        ]
        return _json_response(200, {"count": len(items), "meetings": items})

    if path.startswith("/api/meetings/") and method == "GET":
        mid = path.split("/api/meetings/", 1)[1].strip("/")
        if mid not in _MEETINGS:
            return _json_response(404, {"error": f"Meeting {mid} not found"})
        return _json_response(200, _MEETINGS[mid])

    if path == "/api/analyze" and method == "POST":
        try:
            body = _parse_body(event)
            req = AnalyzeRequest(**body)
        except Exception as exc:  # noqa: BLE001
            return _json_response(400, {"error": f"Invalid request payload: {exc}"})

        try:
            if req.meeting_id and req.meeting_id in _MEETINGS:
                mtg = _MEETINGS[req.meeting_id]
                turns = mtg["turns"]
                speakers = sorted({t["diarized_speaker"] for t in turns})
                overlap_count = int(mtg.get("num_overlap_intervals", 0))
                if req.mode == "raw_baseline":
                    transcript = format_raw_transcript(turns, text_field="whisper_small_text")
                else:
                    transcript = format_diarized_transcript(
                        turns,
                        text_field="whisper_turbo_text",
                        speaker_field="diarized_speaker",
                    )
                gt_transcript = format_diarized_transcript(
                    turns,
                    text_field="ref_text",
                    speaker_field="speaker_label",
                )
                mid = req.meeting_id
            elif req.transcript_text and req.transcript_text.strip():
                parsed_turns, overlaps = parse_custom_transcript(req.transcript_text)
                turn_dicts = [t.model_dump() for t in parsed_turns]
                speakers = sorted(
                    {t.speaker_label for t in parsed_turns if t.speaker_label != "Unattributed"}
                )
                overlap_count = len(overlaps)
                if req.mode == "raw_baseline":
                    transcript = format_raw_transcript(turn_dicts, text_field="ref_text")
                else:
                    transcript = format_diarized_transcript(
                        turn_dicts,
                        text_field="ref_text",
                        speaker_field="speaker_label",
                    )
                gt_transcript = format_diarized_transcript(
                    turn_dicts,
                    text_field="ref_text",
                    speaker_field="speaker_label",
                )
                mid = req.meeting_id or "CUSTOM-TRANSCRIPT"
            else:
                return _json_response(
                    400,
                    {"error": "Provide a valid AMI meeting_id or non-empty transcript_text"},
                )

            extraction, latency_ms, used_model = _EXTRACTOR.extract(
                meeting_id=mid,
                transcript=transcript,
                mode=req.mode,
                speakers_detected=speakers,
                overlap_count=overlap_count,
            )

            judge_score = None
            judge_ms = None
            if req.run_judge:
                judge_score, judge_ms = _EXTRACTOR.judge(
                    ground_truth_transcript=gt_transcript,
                    extraction=extraction,
                )

            resp = AnalyzeResponse(
                meeting_id=mid,
                mode=req.mode,
                model_id=used_model,
                judge_model_id=JUDGE_MODEL_ID if req.run_judge else None,
                live_bedrock=not _EXTRACTOR.offline_stub,
                latency_ms=latency_ms,
                judge_latency_ms=judge_ms,
                extraction=extraction,
                judge=judge_score,
                transcript_preview=transcript[:1200],
            )
            return _json_response(200, resp.model_dump())
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            if "RateLimit" in err_msg or "Throttling" in err_msg or "budget" in err_msg.lower():
                return _json_response(429, {"error": f"Bedrock rate limit reached: {err_msg}"})
            return _json_response(500, {"error": f"Live Bedrock analysis failed: {err_msg}"})

    if path == "/api/tts" and method == "POST":
        try:
            body = _parse_body(event)
            req = TtsRequest(**body)
        except Exception as exc:  # noqa: BLE001
            return _json_response(400, {"error": f"Invalid TTS request: {exc}"})
        try:
            audio_bytes, latency_ms = _synthesize_polly_mp3(req.text.strip(), req.voice_id)
            return _json_response(
                200,
                {
                    "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
                    "content_type": "audio/mpeg",
                    "voice_id": req.voice_id,
                    "engine": "neural",
                    "latency_ms": latency_ms,
                    "chars": len(req.text.strip()),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _json_response(500, {"error": f"Polly TTS synthesis failed: {exc}"})

    return _json_response(404, {"error": f"Route not found: {method} {path}"})
