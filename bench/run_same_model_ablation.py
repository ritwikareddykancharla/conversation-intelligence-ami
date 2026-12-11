"""Add same-model isolation arm (Raw Whisper-small + Claude Haiku 4.5) to results.json.

Separates model upgrade (Nova Lite -> Claude Haiku 4.5) from speech/diarization
engineering lift (Raw Whisper-small -> Diarized Whisper-large-v3-turbo on the
exact same Claude Haiku 4.5 model).
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any

from conv_intel.bedrock_extractor import PRODUCTION_MODEL_ID, BedrockMeetingExtractor
from conv_intel.corpus import load_ami_meetings
from conv_intel.diarization import format_diarized_transcript, format_raw_transcript

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
UI_RESULTS_PATH = REPO_ROOT / "ui" / "data" / "results.json"


def main() -> None:
    unified = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    meetings = load_ami_meetings()
    extractor = BedrockMeetingExtractor(
        region=os.getenv("AWS_REGION", "us-west-2"),
        offline_stub=False,
    )

    bed = unified["bedrock_extraction_benchmark"]
    per_meeting: list[dict[str, Any]] = bed["per_meeting"]
    print(f"[ABLATION] Running Raw Whisper-small + {PRODUCTION_MODEL_ID} on {len(per_meeting)} AMI meetings...")

    judges = []
    lats = []
    for entry in per_meeting:
        mid = entry["meeting_id"]
        turns = meetings[mid]["turns"]
        raw_transcript = format_raw_transcript(turns, text_field="whisper_small_text")
        gt_transcript = format_diarized_transcript(
            turns, text_field="ref_text", speaker_field="speaker_label"
        )

        intel, lat_ms, _ = extractor.extract(
            meeting_id=mid,
            transcript=raw_transcript,
            mode="raw_baseline",
            speakers_detected=[],
            overlap_count=0,
            model_id=PRODUCTION_MODEL_ID,
        )
        j_score, _ = extractor.judge(gt_transcript, intel)
        entry["raw_haiku_ablation"] = {
            "model_id": PRODUCTION_MODEL_ID,
            "latency_ms": lat_ms,
            "extraction": intel.model_dump(),
            "judge": j_score.model_dump(),
        }
        judges.append(j_score.model_dump())
        lats.append(lat_ms)
        print(
            f"  {mid}: RAW-HAIKU owner={j_score.owner_attribution_accuracy*100:.0f}% "
            f"dec={j_score.decision_recall*100:.0f}% prec={j_score.action_item_precision*100:.0f}% "
            f"rub={j_score.rubric_quality_1_to_5:.1f} (vs DIAR-HAIKU owner={entry['production']['judge']['owner_attribution_accuracy']*100:.0f}%)"
        )

    raw_haiku_agg = {
        "model_id": PRODUCTION_MODEL_ID,
        "owner_attribution_acc_pct": round(
            statistics.mean(x["owner_attribution_accuracy"] for x in judges) * 100.0, 1
        ),
        "decision_recall_pct": round(
            statistics.mean(x["decision_recall"] for x in judges) * 100.0, 1
        ),
        "action_item_precision_pct": round(
            statistics.mean(x["action_item_precision"] for x in judges) * 100.0, 1
        ),
        "evidence_grounding_pct": round(
            statistics.mean(x["evidence_grounding"] for x in judges) * 100.0, 1
        ),
        "rubric_quality_1_to_5": round(
            statistics.mean(x["rubric_quality_1_to_5"] for x in judges), 2
        ),
        "total_hallucinated_owners": sum(int(x["hallucinated_owners"]) for x in judges),
        "latency_p50_ms": round(statistics.median(lats), 1),
    }

    after = bed["after_diarized_haiku_4_5"]
    bed["before_raw_haiku_4_5"] = raw_haiku_agg
    bed["same_model_diarization_deltas"] = {
        "owner_attribution_pp": round(
            after["owner_attribution_acc_pct"] - raw_haiku_agg["owner_attribution_acc_pct"], 1
        ),
        "decision_recall_pp": round(
            after["decision_recall_pct"] - raw_haiku_agg["decision_recall_pct"], 1
        ),
        "action_item_precision_pp": round(
            after["action_item_precision_pct"] - raw_haiku_agg["action_item_precision_pct"], 1
        ),
        "evidence_grounding_pp": round(
            after["evidence_grounding_pct"] - raw_haiku_agg["evidence_grounding_pct"], 1
        ),
        "rubric_quality_delta": round(
            after["rubric_quality_1_to_5"] - raw_haiku_agg["rubric_quality_1_to_5"], 2
        ),
    }

    out = json.dumps(unified, indent=2)
    RESULTS_PATH.write_text(out, encoding="utf-8")
    UI_RESULTS_PATH.write_text(out, encoding="utf-8")

    print("\n=== 3-ARM CONTROLLED ABLATION SUMMARY ===")
    b = bed["before_raw_nova_lite"]
    print(f"1. Raw small + Nova Lite:         owner={b['owner_attribution_acc_pct']}%  dec={b['decision_recall_pct']}%  prec={b['action_item_precision_pct']}%  rub={b['rubric_quality_1_to_5']}")
    print(f"2. Raw small + Claude Haiku 4.5:  owner={raw_haiku_agg['owner_attribution_acc_pct']}%  dec={raw_haiku_agg['decision_recall_pct']}%  prec={raw_haiku_agg['action_item_precision_pct']}%  rub={raw_haiku_agg['rubric_quality_1_to_5']}")
    print(f"3. Diarized turbo + Haiku 4.5:    owner={after['owner_attribution_acc_pct']}%  dec={after['decision_recall_pct']}%  prec={after['action_item_precision_pct']}%  rub={after['rubric_quality_1_to_5']}")
    print(f"Same-model diarization lift:      owner=+{bed['same_model_diarization_deltas']['owner_attribution_pp']} pp, dec=+{bed['same_model_diarization_deltas']['decision_recall_pp']} pp, prec=+{bed['same_model_diarization_deltas']['action_item_precision_pp']} pp, rub=+{bed['same_model_diarization_deltas']['rubric_quality_delta']}")


if __name__ == "__main__":
    main()
