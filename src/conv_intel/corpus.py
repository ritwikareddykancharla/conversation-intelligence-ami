"""Loader for real AMI Meeting Corpus benchmark outputs and meeting transcripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
DEFAULT_MEETINGS_PATH = REPO_ROOT / "bench" / "results" / "ami_meetings.jsonl"


def _find_data_file(rel_paths: tuple[str, ...]) -> Path | None:
    """Locate bundled benchmark artifacts across both local src/ and Lambda /var/task/ layouts."""
    here = Path(__file__).resolve()
    roots = [here.parent.parent, here.parents[2] if len(here.parents) > 2 else here.parent, Path("/var/task"), Path.cwd()]
    for root in roots:
        for rel in rel_paths:
            candidate = root / rel
            if candidate.exists():
                return candidate
    return None


def load_benchmark_results(path: Path | None = None) -> dict[str, Any]:
    """Load unified GPU + Bedrock benchmark results JSON."""
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    target = _find_data_file(("bench/results/results.json", "ui/data/results.json"))
    if target is None:
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def load_ami_meetings(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load all real AMI meetings keyed by meeting_id."""
    if path is not None:
        if not path.exists():
            return {}
        target = path
    else:
        target = _find_data_file(("bench/results/ami_meetings.jsonl", "ui/data/ami_meetings.jsonl"))
        if target is None:
            return {}
    meetings: dict[str, dict[str, Any]] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        meetings[rec["meeting_id"]] = rec
    return meetings
