"""AWS Lambda Function URL entrypoint for CloudFront `/api/*`.

Serves real AMI Meeting Corpus audio/diarization timelines, unified GPU + Bedrock
benchmark metrics, and recorded structured extractions (`/api/analyze`). Live AWS
Bedrock and AWS Polly calls are intentionally disabled on the public deployment to
prevent unauthenticated credit usage (all 24 AMI + Polly recap MP3s are served statically
from S3/CloudFront).
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from conv_intel.bedrock_extractor import (
    BASELINE_MODEL_ID,
    JUDGE_MODEL_ID,
    PRODUCTION_MODEL_ID,
)
from conv_intel.corpus import load_ami_meetings, load_benchmark_results
from conv_intel.diarization import (
    format_diarized_transcript,
    format_raw_transcript,
)
from conv_intel.schemas import AnalyzeRequest

_MEETINGS = load_ami_meetings()
_BENCHMARK = load_benchmark_results()
_RECORDED_EVAL_BY_ID: dict[str, dict[str, Any]] = {
    rec["meeting_id"]: rec
    for rec in (_BENCHMARK or {}).get("bedrock_extraction_benchmark", {}).get("per_meeting", [])
    if isinstance(rec, dict) and "meeting_id" in rec
}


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
                "live_bedrock_enabled": False,
                "live_polly_enabled": False,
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

        if req.meeting_id and req.meeting_id in _MEETINGS and req.meeting_id in _RECORDED_EVAL_BY_ID:
            mtg = _MEETINGS[req.meeting_id]
            rec = _RECORDED_EVAL_BY_ID[req.meeting_id]
            arm = rec["baseline"] if req.mode == "raw_baseline" else rec["production"]
            turns = mtg["turns"]
            transcript = (
                format_raw_transcript(turns, text_field="whisper_small_text")
                if req.mode == "raw_baseline"
                else format_diarized_transcript(
                    turns,
                    text_field="whisper_turbo_text",
                    speaker_field="diarized_speaker",
                )
            )
            return _json_response(
                200,
                {
                    "meeting_id": req.meeting_id,
                    "mode": req.mode,
                    "model_id": arm["model_id"],
                    "judge_model_id": JUDGE_MODEL_ID if req.run_judge else None,
                    "live_bedrock": False,
                    "recorded_benchmark": True,
                    "latency_ms": arm["latency_ms"],
                    "judge_latency_ms": arm.get("judge_latency_ms"),
                    "extraction": arm["extraction"],
                    "judge": arm["judge"] if req.run_judge else None,
                    "transcript_preview": transcript[:1200],
                },
            )

        return _json_response(
            403,
            {
                "error": (
                    "Live AWS Bedrock extraction on custom transcripts is disabled on the public deployment "
                    "to prevent unauthenticated credit usage. Inspect any of the 12 recorded AMI meetings "
                    "or run locally with your own AWS credentials."
                )
            },
        )

    if path == "/api/tts" and method == "POST":
        return _json_response(
            403,
            {
                "error": (
                    "Live AWS Polly synthesis is disabled on the public deployment to prevent "
                    "unauthenticated credit usage. Pre-synthesized executive recap MP3s for all 12 "
                    "AMI meetings are playable directly from /audio/tts/<meeting_id>_summary.mp3."
                )
            },
        )

    return _json_response(404, {"error": f"Route not found: {method} {path}"})
