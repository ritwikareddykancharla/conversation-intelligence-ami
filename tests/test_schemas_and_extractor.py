"""Unit tests for Pydantic schemas, JSON extraction, and offline Bedrock extractor."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from conv_intel.bedrock_extractor import (
    BASELINE_MODEL_ID,
    PRODUCTION_MODEL_ID,
    BedrockMeetingExtractor,
    _extract_json_block,
)
from conv_intel.schemas import ActionItem, DecisionItem, JudgeScore, MeetingIntelligence


def test_extract_json_block_handles_markdown_fences_and_preamble() -> None:
    fenced = 'Sure! Here is the JSON:\n```json\n{"executive_summary": "Done.", "decisions": []}\n```\n'
    parsed = _extract_json_block(fenced)
    assert parsed["executive_summary"] == "Done."

    bare = 'Result -> {"owner_attribution_accuracy": 0.92, "hallucinated_owners": 0} end'
    parsed2 = _extract_json_block(bare)
    assert parsed2["owner_attribution_accuracy"] == 0.92


def test_judge_score_bounds_validation() -> None:
    valid = JudgeScore(
        owner_attribution_accuracy=0.91,
        decision_recall=0.85,
        action_item_precision=0.88,
        rubric_quality_1_to_5=4.4,
        evidence_grounding=0.93,
        hallucinated_owners=0,
        rationale="Strong attribution and grounded quotes.",
    )
    assert valid.rubric_quality_1_to_5 == 4.4

    with pytest.raises(ValidationError):
        JudgeScore(
            owner_attribution_accuracy=1.5,
            decision_recall=0.8,
            action_item_precision=0.8,
            rubric_quality_1_to_5=4.0,
            evidence_grounding=0.8,
        )


def test_offline_extractor_differentiates_raw_vs_diarized_modes() -> None:
    ext = BedrockMeetingExtractor(offline_stub=True)
    transcript = (
        "[00.0s-04.0s] Speaker A: We should cut the LCD screen to stay under budget.\n"
        "[03.5s-07.0s] Speaker B [OVERLAP]: I will draft the revised spec sheet tomorrow.\n"
    )
    diar_intel, _, diar_model = ext.extract(
        meeting_id="ES2004a",
        transcript=transcript,
        mode="diarized_structured",
        speakers_detected=["Speaker A", "Speaker B"],
        overlap_count=1,
    )
    raw_intel, _, raw_model = ext.extract(
        meeting_id="ES2004a",
        transcript="We should cut the LCD screen to stay under budget I will draft the revised spec",
        mode="raw_baseline",
        speakers_detected=[],
        overlap_count=0,
    )
    assert diar_model == PRODUCTION_MODEL_ID
    assert raw_model == BASELINE_MODEL_ID
    assert diar_intel.action_items[0].owner == "Speaker B"
    assert diar_intel.action_items[0].overlap_risk is True
    assert raw_intel.action_items[0].owner == "Unattributed"

    diar_score, _ = ext.judge(transcript, diar_intel)
    raw_score, _ = ext.judge(transcript, raw_intel)
    assert diar_score.owner_attribution_accuracy > raw_score.owner_attribution_accuracy
    assert diar_score.rubric_quality_1_to_5 > raw_score.rubric_quality_1_to_5


def test_coerce_intelligence_handles_malformed_fields_gracefully() -> None:
    coerced = BedrockMeetingExtractor._coerce_intelligence(
        data={
            "executive_summary": "The hardware team finalized the button layout and cost ceiling.",
            "decisions": [{"decision": "Use kinetic battery", "proposed_by": "Speaker C", "confidence": "SUPER"}],
            "action_items": ["Send updated CAD render to marketing"],
            "open_risks": [{"risk": "Speech chip adds 3 euros", "severity": "CRITICAL"}],
        },
        meeting_id="TS3003a",
        mode="diarized_structured",
        model_id=PRODUCTION_MODEL_ID,
        speakers=["Speaker A", "Speaker C"],
        overlap_count=2,
    )
    assert isinstance(coerced, MeetingIntelligence)
    assert isinstance(coerced.decisions[0], DecisionItem)
    assert coerced.decisions[0].confidence == "medium"
    assert isinstance(coerced.action_items[0], ActionItem)
    assert coerced.open_risks[0].severity == "medium"
