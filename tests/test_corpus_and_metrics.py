"""Tests for corpus loading, overlap risk attribution, and edge-case parsing."""

from __future__ import annotations

import json
from pathlib import Path

from conv_intel.corpus import load_ami_meetings, load_benchmark_results
from conv_intel.diarization import (
    compute_der_pure_python,
    format_diarized_transcript,
    parse_custom_transcript,
)


def test_load_corpus_helpers_handle_missing_and_valid_files(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    assert load_benchmark_results(missing) == {}
    assert load_ami_meetings(missing) == {}

    sample_bench = tmp_path / "results.json"
    sample_bench.write_text(json.dumps({"project": "ami-test", "ok": True}), encoding="utf-8")
    assert load_benchmark_results(sample_bench)["ok"] is True

    sample_jsonl = tmp_path / "meetings.jsonl"
    sample_jsonl.write_text(
        json.dumps({"meeting_id": "ES2004a", "num_speakers": 4}) + "\n",
        encoding="utf-8",
    )
    loaded = load_ami_meetings(sample_jsonl)
    assert "ES2004a" in loaded
    assert loaded["ES2004a"]["num_speakers"] == 4


def test_parse_custom_transcript_plain_unattributed_lines() -> None:
    raw = "We should simplify the buttons.\nSomeone needs to price the battery pack.\n"
    turns, overlaps = parse_custom_transcript(raw)
    assert len(turns) == 2
    assert all(t.speaker_label == "Unattributed" for t in turns)
    assert overlaps == []


def test_parse_custom_transcript_seconds_range_format() -> None:
    raw = (
        "[0.0s-4.5s] Speaker A: Keep the remote under 12.50 euros.\n"
        "[4.0s-7.0s] Speaker B: I will check supplier quotes for rubber casing.\n"
    )
    turns, overlaps = parse_custom_transcript(raw)
    assert len(turns) == 2
    assert turns[0].start == 0.0
    assert turns[0].end == 4.5
    assert turns[1].has_overlap is True
    assert len(overlaps) == 1


def test_der_false_alarm_when_speech_predicted_during_silence() -> None:
    ref = [(2.0, 6.0, "Speaker A")]
    hyp = [(2.0, 6.0, "SPK_0"), (7.0, 9.0, "SPK_1")]
    res = compute_der_pure_python(ref, hyp, duration_sec=10.0, collar_sec=0.25)
    assert res["false_alarm_pct"] > 30.0
    assert res["missed_speech_pct"] == 0.0
    assert res["speaker_confusion_pct"] == 0.0


def test_format_diarized_transcript_skips_blank_turns() -> None:
    turns = [
        {"start": 0.0, "end": 1.0, "diarized_speaker": "Speaker A", "whisper_turbo_text": "   "},
        {"start": 1.2, "end": 3.0, "diarized_speaker": "Speaker B", "whisper_turbo_text": "Let's ship it."},
    ]
    out = format_diarized_transcript(turns)
    assert out == "[01.2s-03.0s] Speaker B: Let's ship it."
