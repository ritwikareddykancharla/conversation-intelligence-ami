"""Loader for real AMI Meeting Corpus benchmark outputs and meeting transcripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
DEFAULT_MEETINGS_PATH = REPO_ROOT / "bench" / "results" / "ami_meetings.jsonl"


def load_benchmark_results(path: Path | None = None) -> dict[str, Any]:
    """Load unified GPU + Bedrock benchmark results JSON."""
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    target = DEFAULT_RESULTS_PATH
    if not target.exists():
        alt = REPO_ROOT / "ui" / "data" / "results.json"
        if alt.exists():
            target = alt
        else:
            return {}
    return json.loads(target.read_text(encoding="utf-8"))


def load_ami_meetings(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load all real AMI meetings keyed by meeting_id."""
    if path is not None:
        if not path.exists():
            return {}
        target = path
    else:
        target = DEFAULT_MEETINGS_PATH
        if not target.exists():
            alt = REPO_ROOT / "ui" / "data" / "ami_meetings.jsonl"
            if alt.exists():
                target = alt
            else:
                return {}
    meetings: dict[str, dict[str, Any]] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        meetings[rec["meeting_id"]] = rec
    return meetings
