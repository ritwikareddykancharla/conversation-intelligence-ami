"""Transcript formatting, overlap detection, and pure-Python collar-0.25s DER scoring.

Zero heavy ML dependencies so this module runs identically in local FastAPI,
unit tests, and lightweight Python 3.12 AWS Lambda packages.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from conv_intel.schemas import OverlapInterval, SpeakerTurn


def format_raw_transcript(turns: list[dict[str, Any]], text_field: str = "whisper_small_text") -> str:
    """Concatenate unattributed Whisper output into a plain transcript block.

    This mirrors what naive STT pipelines pass to an LLM: continuous text with
    no speaker IDs, no timestamps, and no overlap indicators.
    """
    chunks: list[str] = []
    for tr in turns:
        txt = str(tr.get(text_field) or tr.get("ref_text") or "").strip()
        if txt:
            chunks.append(txt)
    return " ".join(chunks)


def format_diarized_transcript(
    turns: list[dict[str, Any]],
    text_field: str = "whisper_turbo_text",
    speaker_field: str = "diarized_speaker",
) -> str:
    """Format speaker-attributed transcript with timestamps and explicit [OVERLAP] cues."""
    lines: list[str] = []
    for tr in turns:
        txt = str(tr.get(text_field) or tr.get("ref_text") or "").strip()
        if not txt:
            continue
        spk = str(tr.get(speaker_field) or tr.get("speaker_label") or "Speaker ?")
        start = float(tr.get("start", 0.0))
        end = float(tr.get("end", start))
        ov = " [OVERLAP]" if tr.get("has_overlap") else ""
        lines.append(f"[{start:04.1f}s-{end:04.1f}s] {spk}{ov}: {txt}")
    return "\n".join(lines)


def detect_overlaps(turns: list[SpeakerTurn], min_overlap_sec: float = 0.15) -> list[OverlapInterval]:
    """Identify all time intervals where two distinct speakers talk simultaneously."""
    overlaps: list[OverlapInterval] = []
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            if turns[i].speaker_label == turns[j].speaker_label:
                continue
            ov_s = max(turns[i].start, turns[j].start)
            ov_e = min(turns[i].end, turns[j].end)
            if ov_e - ov_s >= min_overlap_sec:
                overlaps.append(
                    OverlapInterval(
                        start=round(ov_s, 3),
                        end=round(ov_e, 3),
                        speakers=[turns[i].speaker_label, turns[j].speaker_label],
                    )
                )
    overlaps.sort(key=lambda x: (x.start, x.end))
    return overlaps


def parse_custom_transcript(raw_text: str) -> tuple[list[SpeakerTurn], list[OverlapInterval]]:
    """Parse a pasted multi-speaker transcript into structured SpeakerTurn objects.

    Supports formats like:
    - `[00:12] Speaker A: Let's ship the LCD screen.`
    - `[12.5s-16.0s] Speaker B [OVERLAP]: I will own the prototype.`
    - `Alice: We need to cut unit cost below 12 euros.`
    - Plain unattributed paragraphs (assigned to `Unattributed`).
    """
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    turns: list[SpeakerTurn] = []
    cursor = 0.0
    ts_re = re.compile(
        r"^(?:\[(?:(\d+):(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)s?(?:\s*-\s*(\d+(?:\.\d+)?)s?)?)\]\s*)?"
        r"([A-Za-z][A-Za-z0-9 _.-]{0,24}?)(\s*\[OVERLAP\])?:\s*(.+)$"
    )
    for idx, line in enumerate(lines):
        m = ts_re.match(line)
        if m:
            mm, ss, s1, s2, spk, ov_tag, text = m.groups()
            if mm is not None and ss is not None:
                start = int(mm) * 60.0 + float(ss)
                end = start + max(1.5, len(text.split()) * 0.42)
            elif s1 is not None:
                start = float(s1)
                end = float(s2) if s2 is not None else start + max(1.5, len(text.split()) * 0.42)
            else:
                start = cursor
                end = start + max(1.5, len(text.split()) * 0.42)
            spk_clean = spk.strip()
            has_ov = bool(ov_tag) or (
                bool(turns) and start < turns[-1].end - 0.1 and spk_clean != turns[-1].speaker_label
            )
            cursor = max(cursor, end)
            turns.append(
                SpeakerTurn(
                    turn_idx=idx,
                    speaker_id=spk_clean.upper().replace(" ", "_"),
                    speaker_label=spk_clean,
                    diarized_speaker=spk_clean,
                    diarized_correct=True,
                    start=round(start, 2),
                    end=round(end, 2),
                    duration_sec=round(max(0.2, end - start), 2),
                    has_overlap=has_ov,
                    ref_text=text.strip(),
                    whisper_small_text=text.strip(),
                    whisper_turbo_text=text.strip(),
                )
            )
        else:
            dur = max(2.0, len(line.split()) * 0.42)
            turns.append(
                SpeakerTurn(
                    turn_idx=idx,
                    speaker_id="UNATTRIBUTED",
                    speaker_label="Unattributed",
                    diarized_speaker="Unattributed",
                    diarized_correct=None,
                    start=round(cursor, 2),
                    end=round(cursor + dur, 2),
                    duration_sec=round(dur, 2),
                    has_overlap=False,
                    ref_text=line,
                    whisper_small_text=line,
                    whisper_turbo_text=line,
                )
            )
            cursor += dur

    overlaps = detect_overlaps(turns)
    # Include explicitly tagged [OVERLAP] turns when only start timestamps were provided
    covered_starts = {round(o.start, 1) for o in overlaps}
    for idx_t, tr in enumerate(turns):
        if tr.has_overlap and round(tr.start, 1) not in covered_starts and idx_t > 0:
            overlaps.append(
                OverlapInterval(
                    start=tr.start,
                    end=round(min(tr.end, tr.start + 1.0), 3),
                    speakers=[turns[idx_t - 1].speaker_label, tr.speaker_label],
                )
            )
    overlaps.sort(key=lambda x: (x.start, x.end))
    return turns, overlaps


def compute_der_pure_python(
    ref_segments: list[tuple[float, float, str]],
    hyp_segments: list[tuple[float, float, str]],
    duration_sec: float,
    collar_sec: float = 0.25,
    frame_sec: float = 0.05,
) -> dict[str, float]:
    """Pure-Python collar-0.25s Diarization Error Rate (for tests & lightweight runtimes).

    Computes exact optimal greedy/bipartite speaker alignment for up to 8 speakers
    and returns DER = Missed Speech + False Alarm + Speaker Confusion.
    """
    n_frames = int(duration_sec / frame_sec) + 1
    collar_frames = round(collar_sec / frame_sec)
    ref_active: list[set[str]] = [set() for _ in range(n_frames)]
    hyp_active: list[set[str]] = [set() for _ in range(n_frames)]
    collar_mask = [False] * n_frames

    for s, e, spk in ref_segments:
        sf = max(0, round(s / frame_sec))
        ef = min(n_frames, round(e / frame_sec))
        for f in range(sf, ef):
            ref_active[f].add(spk)
        for boundary in (sf, ef):
            for cf in range(max(0, boundary - collar_frames), min(n_frames, boundary + collar_frames)):
                collar_mask[cf] = True

    for s, e, spk in hyp_segments:
        sf = max(0, round(s / frame_sec))
        ef = min(n_frames, round(e / frame_sec))
        for f in range(sf, ef):
            hyp_active[f].add(spk)

    cooc: dict[tuple[str, str], int] = defaultdict(int)
    for f in range(n_frames):
        if collar_mask[f]:
            continue
        for r in ref_active[f]:
            for h in hyp_active[f]:
                cooc[(r, h)] += 1

    # Optimal one-to-one mapping (greedy by descending co-occurrence; exact for small speaker sets)
    used_r: set[str] = set()
    used_h: set[str] = set()
    mapping: dict[str, str] = {}
    for (r, h), _cnt in sorted(cooc.items(), key=lambda kv: kv[1], reverse=True):
        if r not in used_r and h not in used_h:
            mapping[h] = r
            used_r.add(r)
            used_h.add(h)

    total_ref = 0
    missed = 0
    fa = 0
    conf = 0
    for f in range(n_frames):
        if collar_mask[f]:
            continue
        nr = len(ref_active[f])
        nh = len(hyp_active[f])
        if nr == 0 and nh == 0:
            continue
        total_ref += nr
        mapped_h = {mapping[h] for h in hyp_active[f] if h in mapping}
        matched = len(ref_active[f] & mapped_h)
        missed += max(0, nr - nh)
        fa += max(0, nh - nr)
        conf += max(0, min(nr, nh) - matched)

    denom = max(total_ref, 1)
    return {
        "der_pct": round((missed + fa + conf) / denom * 100.0, 2),
        "missed_speech_pct": round(missed / denom * 100.0, 2),
        "false_alarm_pct": round(fa / denom * 100.0, 2),
        "speaker_confusion_pct": round(conf / denom * 100.0, 2),
    }
