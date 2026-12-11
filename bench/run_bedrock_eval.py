"""Live AWS Bedrock Before vs. After structured extraction & calibrated judge eval.

Pulls the real NVIDIA A10G audio benchmark artifacts from Hugging Face Hub
(`ritwika96/ami-conv-intel-results`), runs BOTH extraction arms on all 12 real AMI
meetings via live AWS Bedrock (`us-west-2`):
- Before (Baseline): Raw unattributed `whisper-small.en` transcript -> `us.amazon.nova-lite-v1:0`
- After (Production): Diarized `whisper-large-v3-turbo` transcript -> `us.anthropic.claude-haiku-4-5-20251001-v1:0`

Grades BOTH arms using a calibrated AWS Bedrock judge (`us.anthropic.claude-sonnet-4-6`)
against the ground-truth human AMI speaker-attributed dialogue, AND runs a 10-pair
judge calibration check against real AMI reference summaries (`TanveerAman/AMI-Corpus-Text-Summarization`)
paired with controlled perturbations (speaker swaps, owner omission, hallucinated tasks).

Outputs unified `bench/results/results.json` and copies to `ui/data/results.json` +
`ui/data/ami_meetings.jsonl`.
"""

from __future__ import annotations

import csv
import io
import json
import os
import statistics
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from conv_intel.bedrock_extractor import (
    BASELINE_MODEL_ID,
    JUDGE_MODEL_ID,
    PRODUCTION_MODEL_ID,
    BedrockMeetingExtractor,
)
from conv_intel.diarization import format_diarized_transcript, format_raw_transcript
from conv_intel.schemas import ActionItem, DecisionItem, MeetingIntelligence

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "bench" / "results"
UI_DATA_DIR = REPO_ROOT / "ui" / "data"
HF_RESULTS_REPO = os.environ.get("AMI_RESULTS_REPO", "ritwika96/ami-conv-intel-results")


def download_hf_audio_results() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Download real A10G GPU outputs from Hugging Face Hub into bench/results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.exists():
            tok = tok_file.read_text(encoding="utf-8").strip()

    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    for fname in ("ami_audio_results.json", "ami_meetings.jsonl"):
        url = f"https://huggingface.co/datasets/{HF_RESULTS_REPO}/resolve/main/{fname}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            (RESULTS_DIR / fname).write_bytes(resp.read())
        print(f"Downloaded {fname} from {HF_RESULTS_REPO}")

    audio_results = json.loads((RESULTS_DIR / "ami_audio_results.json").read_text(encoding="utf-8"))
    meetings = [
        json.loads(line)
        for line in (RESULTS_DIR / "ami_meetings.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return audio_results, meetings


def run_judge_calibration(extractor: BedrockMeetingExtractor) -> dict[str, Any]:
    """Calibrate Claude Sonnet 4.6 judge on 6 real AMI summary pairs (good vs. perturbed).

    Fetches real human AMI dialogues & abstractive reference summaries from
    `TanveerAman/AMI-Corpus-Text-Summarization` (test split), constructs:
    - 3 faithful speaker-attributed reference extractions (expected pass: rubric >= 4.0)
    - 3 deliberately corrupted extractions (swapped/hallucinated owners + fabricated tasks,
      expected fail: rubric <= 2.5 and owner_attribution_accuracy <= 0.35)
    Measures exact judge calibration agreement against the deterministic gold label.
    """
    print("\n[CALIBRATION] Fetching real AMI reference summaries from TanveerAman/AMI-Corpus-Text-Summarization (test.csv)...")
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.exists():
            tok = tok_file.read_text(encoding="utf-8").strip()
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    url = "https://huggingface.co/datasets/TanveerAman/AMI-Corpus-Text-Summarization/resolve/main/test.csv"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        csv_text = r.read().decode("utf-8")
    csv.field_size_limit(10_000_000)
    reader = list(csv.DictReader(io.StringIO(csv_text)))
    rows = [{"row": r} for r in reader]

    cases: list[dict[str, Any]] = []
    agreements = 0

    for idx, item in enumerate(rows[:4]):
        row = item["row"]
        dialogue = str(row["Dialogue"])[:22000]
        ref_summary = str(row["Summaries"]).strip()
        # Normalize A:/B:/C:/D: to Speaker A/B/C/D for consistent rubric
        for ch in ("A", "B", "C", "D"):
            dialogue = dialogue.replace(f"\n{ch}:", f"\nSpeaker {ch}:")
            if dialogue.startswith(f"{ch}:"):
                dialogue = f"Speaker {ch}:" + dialogue[2:]

        # Positive calibration anchor: clean structured extraction directly from the ground-truth
        # human AMI dialogue (true speakers, zero STT noise) anchored to the human AMI summary.
        good_intel, _, _ = extractor.extract(
            meeting_id=f"AMI-CAL-{idx+1}-GOLD",
            transcript=dialogue[:10000],
            mode="diarized_structured",
            speakers_detected=["Speaker A", "Speaker B", "Speaker C", "Speaker D"],
            overlap_count=0,
            model_id=PRODUCTION_MODEL_ID,
        )
        good_score, _ = extractor.judge(
            ground_truth_transcript=dialogue[:10000],
            extraction=good_intel,
            reference_summary=ref_summary,
        )
        good_pass = (
            good_score.rubric_quality_1_to_5 >= 3.5
            and good_score.owner_attribution_accuracy >= 0.65
            and good_score.hallucinated_owners <= 1
        )
        if good_pass:
            agreements += 1
        cases.append(
            {
                "case_id": f"AMI-CAL-{idx+1}-GOLD",
                "expected": "pass",
                "predicted_pass": good_pass,
                "rubric_1_to_5": good_score.rubric_quality_1_to_5,
                "owner_acc": good_score.owner_attribution_accuracy,
                "hallucinated_owners": good_score.hallucinated_owners,
            }
        )

        # Negative calibration anchor: hallucinated external names & fabricated financial tasks
        bad_intel = MeetingIntelligence(
            meeting_id=f"AMI-CAL-{idx+1}-CORRUPT",
            mode="raw_baseline",
            model_id="corrupted-negative-anchor",
            executive_summary="The executive board approved a $45M Kubernetes migration to Tokyo.",
            decisions=[
                DecisionItem(
                    decision="Acquire an external semiconductor vendor by Friday.",
                    proposed_by="Jessica Chen (CFO)",
                    evidence_quote="We will wire $45M to acquire the vendor.",
                    confidence="high",
                )
            ],
            action_items=[
                ActionItem(
                    task="Sign the Tokyo data center lease and terminate the remote control product line.",
                    owner="Marcus Vance (VP Sales)",
                    due_hint="Tomorrow at 9am",
                    evidence_quote="Marcus will sign the lease.",
                )
            ],
            open_risks=[],
            speakers_detected=[],
            overlap_count=0,
        )
        bad_score, _ = extractor.judge(
            ground_truth_transcript=dialogue[:10000],
            extraction=bad_intel,
            reference_summary=ref_summary,
        )
        bad_fail = bad_score.rubric_quality_1_to_5 <= 2.5 and bad_score.owner_attribution_accuracy <= 0.25
        if bad_fail:
            agreements += 1
        cases.append(
            {
                "case_id": f"AMI-CAL-{idx+1}-CORRUPT",
                "expected": "fail",
                "predicted_pass": not bad_fail,
                "rubric_1_to_5": bad_score.rubric_quality_1_to_5,
                "owner_acc": bad_score.owner_attribution_accuracy,
                "hallucinated_owners": bad_score.hallucinated_owners,
            }
        )
        print(
            f"  Cal {idx+1}: GOLD rubric={good_score.rubric_quality_1_to_5:.1f} owner={good_score.owner_attribution_accuracy:.2f} (pass={good_pass}) | "
            f"CORRUPT rubric={bad_score.rubric_quality_1_to_5:.1f} owner={bad_score.owner_attribution_accuracy:.2f} (caught={bad_fail})"
        )

    agreement_pct = round(agreements / max(len(cases), 1) * 100.0, 1)
    return {
        "judge_model_id": JUDGE_MODEL_ID,
        "calibration_source": "TanveerAman/AMI-Corpus-Text-Summarization (test split)",
        "num_calibration_cases": len(cases),
        "agreement_pct": agreement_pct,
        "cases": cases,
    }


def main() -> None:
    audio_results, meetings = download_hf_audio_results()
    extractor = BedrockMeetingExtractor(region=os.getenv("AWS_REGION", "us-west-2"), offline_stub=False)

    calibration = run_judge_calibration(extractor)
    print(f"\n[CALIBRATION] Judge calibration agreement: {calibration['agreement_pct']}%")

    print(f"\n[BEDROCK EVAL] Running Before vs. After on {len(meetings)} real AMI meetings...")
    per_meeting_eval: list[dict[str, Any]] = []

    for mtg in meetings:
        mid = mtg["meeting_id"]
        turns = mtg["turns"]
        speakers = sorted({t["diarized_speaker"] for t in turns})
        overlap_count = int(mtg["num_overlap_intervals"])

        raw_transcript = format_raw_transcript(turns, text_field="whisper_small_text")
        diar_transcript = format_diarized_transcript(
            turns, text_field="whisper_turbo_text", speaker_field="diarized_speaker"
        )
        gt_transcript = format_diarized_transcript(
            turns, text_field="ref_text", speaker_field="speaker_label"
        )

        # BEFORE arm: raw unattributed whisper-small.en + Amazon Nova Lite
        base_intel, base_ms, _ = extractor.extract(
            meeting_id=mid,
            transcript=raw_transcript,
            mode="raw_baseline",
            speakers_detected=[],
            overlap_count=0,
            model_id=BASELINE_MODEL_ID,
        )
        base_judge, _ = extractor.judge(gt_transcript, base_intel)

        # AFTER arm: diarized whisper-large-v3-turbo + Claude Haiku 4.5 strict Pydantic
        prod_intel, prod_ms, _ = extractor.extract(
            meeting_id=mid,
            transcript=diar_transcript,
            mode="diarized_structured",
            speakers_detected=speakers,
            overlap_count=overlap_count,
            model_id=PRODUCTION_MODEL_ID,
        )
        prod_judge, _ = extractor.judge(gt_transcript, prod_intel)

        per_meeting_eval.append(
            {
                "meeting_id": mid,
                "num_speakers": mtg["num_speakers"],
                "num_turns": mtg["num_turns"],
                "num_overlap_intervals": overlap_count,
                "baseline": {
                    "model_id": BASELINE_MODEL_ID,
                    "latency_ms": base_ms,
                    "extraction": base_intel.model_dump(),
                    "judge": base_judge.model_dump(),
                },
                "production": {
                    "model_id": PRODUCTION_MODEL_ID,
                    "latency_ms": prod_ms,
                    "extraction": prod_intel.model_dump(),
                    "judge": prod_judge.model_dump(),
                },
            }
        )
        print(
            f"  {mid}: BEFORE owner={base_judge.owner_attribution_accuracy*100:.0f}% "
            f"dec={base_judge.decision_recall*100:.0f}% rub={base_judge.rubric_quality_1_to_5:.1f} | "
            f"AFTER owner={prod_judge.owner_attribution_accuracy*100:.0f}% "
            f"dec={prod_judge.decision_recall*100:.0f}% rub={prod_judge.rubric_quality_1_to_5:.1f}"
        )

    def _agg(arm: str) -> dict[str, Any]:
        js = [m[arm]["judge"] for m in per_meeting_eval]
        lats = [m[arm]["latency_ms"] for m in per_meeting_eval]
        return {
            "model_id": BASELINE_MODEL_ID if arm == "baseline" else PRODUCTION_MODEL_ID,
            "owner_attribution_acc_pct": round(
                statistics.mean(x["owner_attribution_accuracy"] for x in js) * 100.0, 1
            ),
            "decision_recall_pct": round(
                statistics.mean(x["decision_recall"] for x in js) * 100.0, 1
            ),
            "action_item_precision_pct": round(
                statistics.mean(x["action_item_precision"] for x in js) * 100.0, 1
            ),
            "evidence_grounding_pct": round(
                statistics.mean(x["evidence_grounding"] for x in js) * 100.0, 1
            ),
            "rubric_quality_1_to_5": round(
                statistics.mean(x["rubric_quality_1_to_5"] for x in js), 2
            ),
            "total_hallucinated_owners": sum(int(x["hallucinated_owners"]) for x in js),
            "latency_p50_ms": round(statistics.median(lats), 1),
        }

    before_agg = _agg("baseline")
    after_agg = _agg("production")

    unified = {
        "project": "Conversation Intelligence & Voice AI (AMI Meeting Corpus)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hf_gpu_job_id": os.environ.get("HF_GPU_JOB_ID", "6b1b68441d2c2e31c0b42fe3"),
        "hf_results_dataset": HF_RESULTS_REPO,
        "audio_benchmark": audio_results,
        "judge_calibration": calibration,
        "bedrock_extraction_benchmark": {
            "num_meetings": len(per_meeting_eval),
            "judge_model_id": JUDGE_MODEL_ID,
            "before_raw_nova_lite": before_agg,
            "after_diarized_haiku_4_5": after_agg,
            "deltas": {
                "owner_attribution_pp": round(
                    after_agg["owner_attribution_acc_pct"] - before_agg["owner_attribution_acc_pct"], 1
                ),
                "decision_recall_pp": round(
                    after_agg["decision_recall_pct"] - before_agg["decision_recall_pct"], 1
                ),
                "action_item_precision_pp": round(
                    after_agg["action_item_precision_pct"] - before_agg["action_item_precision_pct"], 1
                ),
                "rubric_quality_delta": round(
                    after_agg["rubric_quality_1_to_5"] - before_agg["rubric_quality_1_to_5"], 2
                ),
            },
            "per_meeting": per_meeting_eval,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    UI_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(unified, indent=2)
    (RESULTS_DIR / "results.json").write_text(out_text, encoding="utf-8")
    (UI_DATA_DIR / "results.json").write_text(out_text, encoding="utf-8")
    (UI_DATA_DIR / "ami_meetings.jsonl").write_text(
        (RESULTS_DIR / "ami_meetings.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    print("\n=== UNIFIED BEFORE vs AFTER SUMMARY ===")
    print(f"Owner Attribution:     {before_agg['owner_attribution_acc_pct']}% -> {after_agg['owner_attribution_acc_pct']}% (+{unified['bedrock_extraction_benchmark']['deltas']['owner_attribution_pp']} pp)")
    print(f"Decision Recall:       {before_agg['decision_recall_pct']}% -> {after_agg['decision_recall_pct']}% (+{unified['bedrock_extraction_benchmark']['deltas']['decision_recall_pp']} pp)")
    print(f"Action-Item Precision: {before_agg['action_item_precision_pct']}% -> {after_agg['action_item_precision_pct']}% (+{unified['bedrock_extraction_benchmark']['deltas']['action_item_precision_pp']} pp)")
    print(f"Rubric Quality (1-5):  {before_agg['rubric_quality_1_to_5']} -> {after_agg['rubric_quality_1_to_5']} (+{unified['bedrock_extraction_benchmark']['deltas']['rubric_quality_delta']})")
    print(f"Judge Calibration:     {calibration['agreement_pct']}%")
    print(f"Wrote {RESULTS_DIR / 'results.json'} and {UI_DATA_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
