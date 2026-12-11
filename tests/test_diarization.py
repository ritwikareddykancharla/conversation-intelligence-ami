"""Unit tests for diarization math, overlap detection, and transcript formatting."""

from __future__ import annotations

import pytest

from conv_intel.diarization import (
    compute_der_pure_python,
    detect_overlaps,
    format_diarized_transcript,
    format_raw_transcript,
    parse_custom_transcript,
)
from conv_intel.schemas import SpeakerTurn


def test_compute_der_perfect_with_label_permutation() -> None:
    ref = [(0.0, 4.0, "Speaker A"), (4.5, 9.0, "Speaker B")]
    hyp = [(0.0, 4.0, "SPK_1"), (4.5, 9.0, "SPK_0")]
    res = compute_der_pure_python(ref, hyp, duration_sec=10.0, collar_sec=0.25)
    assert res["der_pct"] == 0.0
    assert res["missed_speech_pct"] == 0.0
    assert res["false_alarm_pct"] == 0.0
    assert res["speaker_confusion_pct"] == 0.0


def test_compute_der_detects_speaker_confusion() -> None:
    ref = [(0.0, 4.0, "Speaker A"), (5.0, 9.0, "Speaker B")]
    # Single speaker assigned to both turns -> second turn is 100% confused
    hyp = [(0.0, 4.0, "SPK_0"), (5.0, 9.0, "SPK_0")]
    res = compute_der_pure_python(ref, hyp, duration_sec=10.0, collar_sec=0.25)
    assert res["speaker_confusion_pct"] > 40.0
    assert res["der_pct"] == pytest.approx(
        res["missed_speech_pct"] + res["false_alarm_pct"] + res["speaker_confusion_pct"],
        abs=0.05,
    )


def test_compute_der_detects_missed_overlap_speech() -> None:
    ref = [(0.0, 6.0, "Speaker A"), (2.0, 5.0, "Speaker B")]
    hyp = [(0.0, 6.0, "SPK_0")]
    res = compute_der_pure_python(ref, hyp, duration_sec=7.0, collar_sec=0.25)
    assert res["missed_speech_pct"] > 20.0
    assert res["der_pct"] > 20.0


def test_detect_overlaps_ignores_same_speaker_and_short_glitches() -> None:
    turns = [
        SpeakerTurn(turn_idx=0, speaker_label="Speaker A", start=0.0, end=4.0, duration_sec=4.0),
        SpeakerTurn(turn_idx=1, speaker_label="Speaker B", start=3.2, end=6.0, duration_sec=2.8),
        SpeakerTurn(turn_idx=2, speaker_label="Speaker B", start=5.9, end=8.0, duration_sec=2.1),
        SpeakerTurn(turn_idx=3, speaker_label="Speaker C", start=7.95, end=9.5, duration_sec=1.55),
    ]
    overlaps = detect_overlaps(turns, min_overlap_sec=0.15)
    assert len(overlaps) == 1
    assert overlaps[0].start == 3.2
    assert overlaps[0].end == 4.0
    assert overlaps[0].speakers == ["Speaker A", "Speaker B"]


def test_parse_custom_transcript_with_timestamps_and_overlap_tags() -> None:
    raw = (
        "[00:02] Speaker A: We should ship the tactile scroll wheel.\n"
        "[00:05] Speaker B [OVERLAP]: Agreed, I will send the BOM cost estimate by Thursday.\n"
        "Speaker C: Let's keep battery life above two weeks.\n"
    )
    turns, overlaps = parse_custom_transcript(raw)
    assert len(turns) == 3
    assert turns[0].speaker_label == "Speaker A"
    assert turns[1].has_overlap is True
    assert turns[2].speaker_label == "Speaker C"
    assert len(overlaps) >= 1


def test_format_raw_vs_diarized_transcript() -> None:
    turns = [
        {
            "start": 1.0,
            "end": 3.5,
            "diarized_speaker": "Speaker A",
            "has_overlap": False,
            "whisper_small_text": "let us lock the casing",
            "whisper_turbo_text": "Let's lock the casing material today.",
        },
        {
            "start": 3.0,
            "end": 5.2,
            "diarized_speaker": "Speaker B",
            "has_overlap": True,
            "whisper_small_text": "i can prototype rubber",
            "whisper_turbo_text": "I can prototype the rubberized grip by Friday.",
        },
    ]
    raw = format_raw_transcript(turns)
    diar = format_diarized_transcript(turns)
    assert "Speaker A" not in raw
    assert "[OVERLAP]" not in raw
    assert "[01.0s-03.5s] Speaker A:" in diar
    assert "[03.0s-05.2s] Speaker B [OVERLAP]:" in diar
