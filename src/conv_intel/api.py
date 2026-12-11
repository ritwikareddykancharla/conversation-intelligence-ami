"""FastAPI application for local development and API verification."""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import boto3
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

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

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "ui"

app = FastAPI(
    title="Conversation Intelligence & Voice AI (AMI Corpus)",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_extractor() -> BedrockMeetingExtractor:
    return BedrockMeetingExtractor()


@app.get("/api/health")
def health() -> dict[str, Any]:
    meetings = load_ami_meetings()
    return {
        "status": "ok",
        "service": "conversation-intelligence-ami",
        "version": "1.0.0",
        "aws_region": os.getenv("AWS_REGION", "us-west-2"),
        "baseline_model_id": BASELINE_MODEL_ID,
        "production_model_id": PRODUCTION_MODEL_ID,
        "judge_model_id": JUDGE_MODEL_ID,
        "rate_limiter_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
        "ami_meetings_loaded": len(meetings),
    }


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    data = load_benchmark_results()
    if not data:
        raise HTTPException(status_code=404, detail="Benchmark results not yet generated")
    return data


@app.get("/api/meetings")
def list_meetings() -> dict[str, Any]:
    meetings = load_ami_meetings()
    items = [
        {
            "meeting_id": m["meeting_id"],
            "window_duration_sec": m["window_duration_sec"],
            "num_speakers": m["num_speakers"],
            "num_turns": m["num_turns"],
            "num_overlap_intervals": m["num_overlap_intervals"],
            "speaker_labels": list(m.get("speaker_map", {}).values()),
        }
        for m in meetings.values()
    ]
    return {"count": len(items), "meetings": items}


@app.get("/api/meetings/{meeting_id}")
def get_meeting(meeting_id: str) -> dict[str, Any]:
    meetings = load_ami_meetings()
    if meeting_id not in meetings:
        raise HTTPException(status_code=404, detail=f"Meeting {meeting_id} not found")
    return meetings[meeting_id]


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_meeting(req: AnalyzeRequest) -> AnalyzeResponse:
    meetings = load_ami_meetings()
    extractor = _get_extractor()

    if req.meeting_id and req.meeting_id in meetings:
        mtg = meetings[req.meeting_id]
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
        speakers = sorted({t.speaker_label for t in parsed_turns if t.speaker_label != "Unattributed"})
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
        raise HTTPException(
            status_code=400,
            detail="Provide a valid AMI meeting_id or non-empty transcript_text",
        )

    extraction, latency_ms, used_model = extractor.extract(
        meeting_id=mid,
        transcript=transcript,
        mode=req.mode,
        speakers_detected=speakers,
        overlap_count=overlap_count,
    )

    judge_score = None
    judge_ms = None
    if req.run_judge:
        judge_score, judge_ms = extractor.judge(
            ground_truth_transcript=gt_transcript,
            extraction=extraction,
        )

    return AnalyzeResponse(
        meeting_id=mid,
        mode=req.mode,
        model_id=used_model,
        judge_model_id=JUDGE_MODEL_ID if req.run_judge else None,
        live_bedrock=not extractor.offline_stub,
        latency_ms=latency_ms,
        judge_latency_ms=judge_ms,
        extraction=extraction,
        judge=judge_score,
        transcript_preview=transcript[:1200],
    )


@app.post("/api/tts")
def synthesize_tts(req: TtsRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    clean_text = req.text.strip()[:900]
    if os.getenv("CONV_INTEL_OFFLINE", "0") == "1":
        audio_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00" + b"\x00" * 64
        latency_ms = 1.0
    else:
        polly = boto3.client("polly", region_name=os.getenv("AWS_REGION", "us-west-2"))
        resp = polly.synthesize_speech(
            Text=clean_text,
            OutputFormat="mp3",
            VoiceId=req.voice_id,
            Engine="neural",
        )
        audio_bytes = resp["AudioStream"].read()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        "content_type": "audio/mpeg",
        "voice_id": req.voice_id,
        "engine": "neural",
        "latency_ms": latency_ms,
        "chars": len(clean_text),
    }


if UI_DIR.exists():
    app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
