#!/usr/bin/env python3
"""Export real playable MP3 audio for all 12 benchmarked AMI meetings + spoken executive recaps.

1. Downloads real AMI test split parquet shards (`edinburghcstr/ami`, ihm config) from Hugging Face.
2. Reconstructs the exact 12 continuous 16 kHz mixed waveforms matching `ui/data/ami_meetings.jsonl`
   (preserving every real acoustic overlap and exact turn start/end timestamps) and encodes
   speech-optimized mono MP3s to `ui/audio/ami/<meeting_id>.mp3`.
3. Synthesizes crisp spoken executive summary MP3s via AWS Polly Neural (`Joanna`) from the
   real production Bedrock extractions in `ui/data/results.json` to
   `ui/audio/tts/<meeting_id>_summary.mp3`.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

SR = 16000
REPO_ROOT = Path(__file__).resolve().parent.parent
MEETINGS_JSONL = REPO_ROOT / "ui" / "data" / "ami_meetings.jsonl"
RESULTS_JSON = REPO_ROOT / "ui" / "data" / "results.json"
AMI_AUDIO_DIR = REPO_ROOT / "ui" / "audio" / "ami"
TTS_AUDIO_DIR = REPO_ROOT / "ui" / "audio" / "tts"

SHARDS = [
    "ihm/test-00000-of-00004.parquet",
    "ihm/test-00001-of-00004.parquet",
    "ihm/test-00002-of-00004.parquet",
    "ihm/test-00003-of-00004.parquet",
]


def decode_audio_16k(audio_cell: dict[str, Any]) -> np.ndarray:
    raw_bytes = audio_cell.get("bytes")
    if not raw_bytes:
        raise ValueError("Missing audio bytes in parquet row")
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        gcd = np.gcd(sr, SR)
        data = resample_poly(data, SR // gcd, sr // gcd).astype(np.float32)
    return data


def normalize_speech(wav: np.ndarray) -> np.ndarray:
    """Gentle peak + RMS normalization so headset voices sound clear without clipping."""
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak < 1e-6:
        return wav
    # Normalize RMS toward -16 dBFS (0.16) with peak ceiling at 0.92
    rms = float(np.sqrt(np.mean(wav * wav))) + 1e-8
    gain = min(0.18 / rms, 0.92 / peak)
    out = np.tanh(wav * gain * 1.05) / np.tanh(1.05)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def wav_to_mp3(wav: np.ndarray, sr: int, out_mp3: Path) -> None:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        sf.write(tmp_wav, wav, sr, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_wav),
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "48k",
                str(out_mp3),
            ],
            check=True,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def export_ami_meeting_mp3s() -> None:
    meetings = [json.loads(line) for line in MEETINGS_JSONL.read_text().splitlines() if line.strip()]
    target_by_id = {m["meeting_id"]: m for m in meetings}
    print(f"[1/2] Loaded {len(meetings)} benchmarked AMI meeting windows from {MEETINGS_JSONL}")

    # Index parquet rows for only the 12 target meetings
    shard_paths: dict[str, str] = {}
    rows_by_meeting: dict[str, list[tuple[str, int, float, float, str, str]]] = defaultdict(list)

    for shard in SHARDS:
        print(f"  Fetching {shard} from edinburghcstr/ami...")
        local = hf_hub_download(
            repo_id="edinburghcstr/ami",
            filename=shard,
            repo_type="dataset",
        )
        shard_paths[shard] = local
        tbl = pq.read_table(
            local,
            columns=["meeting_id", "begin_time", "end_time", "speaker_id", "text"],
        )
        mids = tbl["meeting_id"].to_pylist()
        begs = tbl["begin_time"].to_pylist()
        ends = tbl["end_time"].to_pylist()
        spks = tbl["speaker_id"].to_pylist()
        txts = tbl["text"].to_pylist()
        for idx, (m, b, e, s, t) in enumerate(zip(mids, begs, ends, spks, txts)):
            if m in target_by_id:
                rows_by_meeting[m].append((shard, idx, float(b), float(e), str(s), str(t).strip()))

    # Match exact turns in each benchmarked window
    needed_rows: dict[str, set[int]] = defaultdict(set)
    matched_turns: dict[str, list[tuple[dict[str, Any], tuple[str, int]]]] = {}

    for mid, mtg in target_by_id.items():
        w0 = float(mtg["window_abs_start"])
        candidates = rows_by_meeting[mid]
        matched: list[tuple[dict[str, Any], tuple[str, int]]] = []
        used: set[tuple[str, int]] = set()
        for tr in mtg["turns"]:
            target_b = w0 + float(tr["start"])
            target_spk = tr["speaker_id"]
            target_txt = tr["ref_text"].strip()
            best = None
            best_err = 9999.0
            for shard, ridx, b, e, spk, txt in candidates:
                key = (shard, ridx)
                if key in used:
                    continue
                if spk != target_spk:
                    continue
                err = abs(b - target_b)
                if txt == target_txt and err < 0.25:
                    best = key
                    best_err = err
                    break
                if err < best_err and err < 0.5:
                    best = key
                    best_err = err
            if best is None:
                raise RuntimeError(f"Could not match turn {tr['turn_idx']} in {mid} ({target_b:.2f}s)")
            used.add(best)
            needed_rows[best[0]].add(best[1])
            matched.append((tr, best))
        matched_turns[mid] = matched

    # Decode only needed audio rows
    audio_cache: dict[tuple[str, int], np.ndarray] = {}
    for shard, row_ids in needed_rows.items():
        tbl = pq.read_table(shard_paths[shard], columns=["audio"])
        col = tbl["audio"]
        for ridx in sorted(row_ids):
            audio_cache[(shard, ridx)] = decode_audio_16k(col[ridx].as_py())

    # Mix continuous 16 kHz audio and encode MP3s
    for mid, mtg in target_by_id.items():
        dur = float(mtg["window_duration_sec"])
        total_samples = int(np.ceil((dur + 0.5) * SR))
        mixed = np.zeros(total_samples, dtype=np.float32)
        for tr, key in matched_turns[mid]:
            s_idx = max(0, int(round(float(tr["start"]) * SR)))
            w = audio_cache[key]
            e_idx = min(total_samples, s_idx + len(w))
            mixed[s_idx:e_idx] += w[: e_idx - s_idx]
        mixed = normalize_speech(mixed)
        out_mp3 = AMI_AUDIO_DIR / f"{mid}.mp3"
        wav_to_mp3(mixed, SR, out_mp3)
        size_kb = out_mp3.stat().st_size / 1024.0
        print(f"  Exported {out_mp3.relative_to(REPO_ROOT)} ({dur:.1f}s, {size_kb:.0f} KB)")


def export_polly_summary_mp3s() -> None:
    print("[2/2] Synthesizing spoken executive summaries with AWS Polly Neural (Joanna)...")
    TTS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_JSON.read_text())
    per_meeting = results["bedrock_extraction_benchmark"]["per_meeting"]

    region = os.environ.get("AWS_REGION", "us-west-2")
    if os.environ.get("AWS_ACCESS_KEY_ID"):
        polly = boto3.client("polly", region_name=region)
    else:
        session = boto3.Session(
            profile_name=os.environ.get("AWS_PROFILE", "portfolio"),
            region_name=region,
        )
        polly = session.client("polly")

    for rec in per_meeting:
        mid = rec["meeting_id"]
        ext = rec["production"]["extraction"]
        summary = (ext.get("executive_summary") or "").strip()
        actions = ext.get("action_items") or []
        top_action = next((a for a in actions if str(a.get("owner", "")).startswith("Speaker ")), None) or (
            actions[0] if actions else None
        )
        parts = [f"Executive brief for AMI meeting {mid}.", summary]
        if top_action:
            parts.append(f"Top action item assigned to {top_action['owner']}: {top_action['task']}.")
        script = " ".join(p for p in parts if p)[:900]

        resp = polly.synthesize_speech(
            Text=script,
            OutputFormat="mp3",
            VoiceId="Joanna",
            Engine="neural",
        )
        audio_bytes = resp["AudioStream"].read()
        out_mp3 = TTS_AUDIO_DIR / f"{mid}_summary.mp3"
        out_mp3.write_bytes(audio_bytes)
        print(f"  Synthesized {out_mp3.relative_to(REPO_ROOT)} ({len(audio_bytes) / 1024.0:.0f} KB)")


if __name__ == "__main__":
    import sys

    if "--tts-only" not in sys.argv:
        export_ami_meeting_mp3s()
    export_polly_summary_mp3s()
    print("Done! All AMI meeting recordings and spoken executive recaps exported.")
