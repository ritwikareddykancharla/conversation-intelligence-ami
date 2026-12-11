"""AWS Bedrock structured meeting intelligence extractor & calibrated LLM-as-Judge.

Compares two real extraction paths on the AMI Meeting Corpus:
- Before (Baseline): Raw unattributed whisper-small.en transcript + Amazon Nova Lite
- After (Production): Diarized whisper-large-v3-turbo transcript + Claude Haiku 4.5
  with strict Pydantic v2 schema validation and overlap-aware owner attribution.

Evaluates both arms with a calibrated judge (Claude Sonnet 4.6) scored against
ground-truth AMI speaker-attributed transcripts.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Literal

import boto3
from pydantic import ValidationError

from conv_intel.schemas import (
    ActionItem,
    DecisionItem,
    JudgeScore,
    MeetingIntelligence,
    OpenRisk,
)

BASELINE_MODEL_ID = "us.amazon.nova-lite-v1:0"
PRODUCTION_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
JUDGE_MODEL_ID = "us.anthropic.claude-sonnet-4-6"


def _extract_json_block(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (handles fenced code blocks)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class BedrockMeetingExtractor:
    """Calls AWS Bedrock Converse API for structured extraction & calibrated judging."""

    def __init__(
        self,
        region: str | None = None,
        offline_stub: bool | None = None,
    ) -> None:
        self.region = region or os.getenv("AWS_REGION", "us-west-2")
        if offline_stub is None:
            offline_stub = os.getenv("CONV_INTEL_OFFLINE", "0") == "1"
        self.offline_stub = offline_stub
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self.region)
        return self._client

    def _converse_json(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        client = self._get_client()
        last_err: Exception | None = None
        prompt = user_prompt
        for attempt in range(2):
            resp = client.converse(
                modelId=model_id,
                system=[{"text": system_prompt}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0.0, "maxTokens": max_tokens},
            )
            blocks = resp["output"]["message"]["content"]
            text = "\n".join(b.get("text", "") for b in blocks if "text" in b)
            try:
                parsed = _extract_json_block(text)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return parsed, latency_ms
            except json.JSONDecodeError as exc:
                last_err = exc
                if attempt == 0:
                    prompt = (
                        user_prompt
                        + "\n\nIMPORTANT: Keep evidence_quote values short (<15 words) with no inner double quotes, "
                        "and return ONLY a complete, strictly valid JSON object."
                    )
        raise last_err  # type: ignore[misc]

    def extract(
        self,
        meeting_id: str,
        transcript: str,
        mode: Literal["raw_baseline", "diarized_structured"] = "diarized_structured",
        speakers_detected: list[str] | None = None,
        overlap_count: int = 0,
        model_id: str | None = None,
    ) -> tuple[MeetingIntelligence, float, str]:
        """Extract decisions, owner-attributed action items, risks, and summary."""
        chosen_model = model_id or (
            BASELINE_MODEL_ID if mode == "raw_baseline" else PRODUCTION_MODEL_ID
        )
        speakers = speakers_detected or []

        if self.offline_stub:
            intel = self._offline_extract(
                meeting_id=meeting_id,
                transcript=transcript,
                mode=mode,
                model_id=chosen_model,
                speakers=speakers,
                overlap_count=overlap_count,
            )
            return intel, 42.0, chosen_model

        if mode == "raw_baseline":
            system_prompt = (
                "You summarize meeting transcripts into JSON. "
                "Return ONLY valid JSON with keys: executive_summary (string), "
                "decisions (list of {decision, proposed_by, evidence_quote, confidence}), "
                "action_items (list of {task, owner, due_hint, evidence_quote}), "
                "open_risks (list of {risk, raised_by, severity, evidence_quote})."
            )
            user_prompt = (
                f"Meeting ID: {meeting_id}\n\n"
                f"Raw Transcript (no speaker labels):\n{transcript[:9000]}\n\n"
                "Summarize this meeting and extract decisions, action items with owners, and open risks as JSON."
            )
        else:
            system_prompt = (
                "You are a precision Conversation Intelligence extractor for multi-speaker engineering "
                "and product design meetings. Every line has a timestamp, speaker label (e.g., Speaker A), "
                "and optional [OVERLAP] tag when two people speak at once.\n"
                "Rules:\n"
                "1. Ground EVERY decision, action item, and open risk in an exact short verbatim evidence_quote.\n"
                "2. Attribute `owner`, `proposed_by`, and `raised_by` ONLY to the exact speaker label "
                "present in the transcript (e.g. 'Speaker A'). NEVER invent names or guess an owner "
                "if none is explicitly speaking or addressed; use 'Unattributed' if truly unclear.\n"
                "3. Set `overlap_risk: true` on any action item committed during or immediately adjacent to an [OVERLAP] turn.\n"
                "4. Extract 2-4 concrete decisions, 2-4 specific action items, and 1-3 open risks.\n"
                "5. Return ONLY raw valid JSON matching this schema:\n"
                "{\n"
                '  "executive_summary": "2-3 crisp plain-English sentences summarizing the meeting outcome.",\n'
                '  "decisions": [{"decision": "...", "proposed_by": "Speaker A", "evidence_quote": "...", "timestamp_sec": 12.4, "confidence": "high"}],\n'
                '  "action_items": [{"task": "...", "owner": "Speaker B", "due_hint": "Next meeting", "evidence_quote": "...", "timestamp_sec": 34.1, "overlap_risk": false}],\n'
                '  "open_risks": [{"risk": "...", "raised_by": "Speaker C", "severity": "medium", "evidence_quote": "..."}]\n'
                "}"
            )
            user_prompt = (
                f"Meeting ID: {meeting_id}\n"
                f"Detected Speakers: {', '.join(speakers) if speakers else 'See transcript labels'}\n"
                f"Acoustic Overlaps Detected: {overlap_count}\n\n"
                f"Diarized Transcript:\n{transcript[:10000]}\n\n"
                "Return ONLY valid JSON."
            )

        data, latency_ms = self._converse_json(chosen_model, system_prompt, user_prompt)
        intel = self._coerce_intelligence(
            data=data,
            meeting_id=meeting_id,
            mode=mode,
            model_id=chosen_model,
            speakers=speakers,
            overlap_count=overlap_count,
        )
        return intel, latency_ms, chosen_model

    def judge(
        self,
        ground_truth_transcript: str,
        extraction: MeetingIntelligence,
        reference_summary: str | None = None,
        judge_model_id: str = JUDGE_MODEL_ID,
    ) -> tuple[JudgeScore, float]:
        """Grade an extraction against ground-truth human AMI speaker-attributed dialogue."""
        if self.offline_stub:
            is_diar = extraction.mode == "diarized_structured"
            return (
                JudgeScore(
                    owner_attribution_accuracy=0.88 if is_diar else 0.18,
                    decision_recall=0.84 if is_diar else 0.52,
                    action_item_precision=0.86 if is_diar else 0.48,
                    rubric_quality_1_to_5=4.3 if is_diar else 2.4,
                    evidence_grounding=0.90 if is_diar else 0.45,
                    hallucinated_owners=0 if is_diar else 2,
                    rationale=(
                        "Offline stub judge: diarized extraction preserves speaker labels and grounding."
                        if is_diar
                        else "Offline stub judge: raw transcript lacks speaker identity for owner attribution."
                    ),
                ),
                35.0,
            )

        system_prompt = (
            "You are a strict, calibrated evaluation judge for multi-speaker meeting intelligence.\n"
            "You are given the GROUND-TRUTH human-transcribed AMI meeting dialogue with true speaker labels "
            "(Speaker A, Speaker B, Speaker C, Speaker D) and a candidate JSON extraction produced by an AI pipeline.\n"
            "Score the candidate extraction strictly and objectively:\n"
            "- owner_attribution_accuracy (0.0 to 1.0): Fraction of extracted action items and decisions whose "
            "attributed speaker (`owner` / `proposed_by`) matches the ACTUAL speaker in the ground-truth dialogue. "
            "If an item says 'Unattributed' or 'Unknown' or 'Team' when a real speaker committed to it, or names "
            "the WRONG speaker, score that item 0.0!\n"
            "- decision_recall (0.0 to 1.0): Fraction of the real decisions/agreements in the ground-truth dialogue "
            "captured accurately.\n"
            "- action_item_precision (0.0 to 1.0): Fraction of extracted action items that are genuine, specific follow-ups "
            "supported by the dialogue (penalize vague or fabricated tasks).\n"
            "- evidence_grounding (0.0 to 1.0): Fraction of items accurately grounded in what was actually said.\n"
            "- rubric_quality_1_to_5 (1.0 to 5.0): Overall executive usefulness (1=unusable, 3=usable summary but missing "
            "ownership/specificity, 5=accurate, grounded, speaker-attributed decisions & tasks).\n"
            "- hallucinated_owners (integer >= 0): Count of action items/decisions assigned to a fabricated name or wrong speaker.\n"
            "- rationale (string): 1-2 crisp sentences explaining the exact score.\n"
            "Return ONLY valid JSON with those exact 7 keys."
        )
        ref_block = f"\nAMI Reference Context:\n{reference_summary}\n" if reference_summary else ""
        user_prompt = (
            f"GROUND-TRUTH HUMAN TRANSCRIPT (with true speaker labels):\n{ground_truth_transcript[:9500]}\n"
            f"{ref_block}\n"
            f"CANDIDATE EXTRACTION JSON:\n{extraction.model_dump_json(indent=2)}\n\n"
            "Return ONLY valid JSON with keys: owner_attribution_accuracy, decision_recall, "
            "action_item_precision, rubric_quality_1_to_5, evidence_grounding, hallucinated_owners, rationale."
        )
        data, latency_ms = self._converse_json(judge_model_id, system_prompt, user_prompt, max_tokens=500)
        score = JudgeScore(
            owner_attribution_accuracy=min(1.0, max(0.0, float(data.get("owner_attribution_accuracy", 0.0)))),
            decision_recall=min(1.0, max(0.0, float(data.get("decision_recall", 0.0)))),
            action_item_precision=min(1.0, max(0.0, float(data.get("action_item_precision", 0.0)))),
            rubric_quality_1_to_5=min(5.0, max(1.0, float(data.get("rubric_quality_1_to_5", 1.0)))),
            evidence_grounding=min(1.0, max(0.0, float(data.get("evidence_grounding", 0.0)))),
            hallucinated_owners=max(0, int(data.get("hallucinated_owners", 0))),
            rationale=str(data.get("rationale", ""))[:400],
        )
        return score, latency_ms

    @staticmethod
    def _coerce_intelligence(
        data: dict[str, Any],
        meeting_id: str,
        mode: Literal["raw_baseline", "diarized_structured"],
        model_id: str,
        speakers: list[str],
        overlap_count: int,
    ) -> MeetingIntelligence:
        decisions: list[DecisionItem] = []
        for raw_d in data.get("decisions") or []:
            if isinstance(raw_d, str) and len(raw_d.strip()) >= 3:
                decisions.append(DecisionItem(decision=raw_d.strip()))
            elif isinstance(raw_d, dict) and raw_d.get("decision"):
                conf = str(raw_d.get("confidence", "high")).lower()
                if conf not in ("high", "medium", "low"):
                    conf = "medium"
                ts = raw_d.get("timestamp_sec")
                try:
                    ts_val = float(ts) if ts is not None and float(ts) >= 0 else None
                except (TypeError, ValueError):
                    ts_val = None
                decisions.append(
                    DecisionItem(
                        decision=str(raw_d["decision"]).strip(),
                        proposed_by=str(raw_d.get("proposed_by") or "Unattributed").strip(),
                        evidence_quote=str(raw_d.get("evidence_quote") or "").strip(),
                        timestamp_sec=ts_val,
                        confidence=conf,  # type: ignore[arg-type]
                    )
                )

        actions: list[ActionItem] = []
        for raw_a in data.get("action_items") or []:
            if isinstance(raw_a, str) and len(raw_a.strip()) >= 3:
                actions.append(ActionItem(task=raw_a.strip()))
            elif isinstance(raw_a, dict) and raw_a.get("task"):
                ts = raw_a.get("timestamp_sec")
                try:
                    ts_val = float(ts) if ts is not None and float(ts) >= 0 else None
                except (TypeError, ValueError):
                    ts_val = None
                actions.append(
                    ActionItem(
                        task=str(raw_a["task"]).strip(),
                        owner=str(raw_a.get("owner") or "Unattributed").strip(),
                        due_hint=str(raw_a.get("due_hint") or "Unspecified").strip(),
                        evidence_quote=str(raw_a.get("evidence_quote") or "").strip(),
                        timestamp_sec=ts_val,
                        overlap_risk=bool(raw_a.get("overlap_risk", False)),
                    )
                )

        risks: list[OpenRisk] = []
        for raw_r in data.get("open_risks") or []:
            if isinstance(raw_r, str) and len(raw_r.strip()) >= 3:
                risks.append(OpenRisk(risk=raw_r.strip()))
            elif isinstance(raw_r, dict) and raw_r.get("risk"):
                sev = str(raw_r.get("severity", "medium")).lower()
                if sev not in ("high", "medium", "low"):
                    sev = "medium"
                risks.append(
                    OpenRisk(
                        risk=str(raw_r["risk"]).strip(),
                        raised_by=str(raw_r.get("raised_by") or "Unattributed").strip(),
                        severity=sev,  # type: ignore[arg-type]
                        evidence_quote=str(raw_r.get("evidence_quote") or "").strip(),
                    )
                )

        summary = str(data.get("executive_summary") or "Meeting transcript analyzed.").strip()
        if len(summary) < 10:
            summary = f"Structured summary extracted for meeting {meeting_id}."

        try:
            return MeetingIntelligence(
                meeting_id=meeting_id,
                mode=mode,
                model_id=model_id,
                executive_summary=summary,
                decisions=decisions,
                action_items=actions,
                open_risks=risks,
                speakers_detected=speakers,
                overlap_count=overlap_count,
            )
        except ValidationError:
            return MeetingIntelligence(
                meeting_id=meeting_id,
                mode=mode,
                model_id=model_id,
                executive_summary=f"Structured summary extracted for meeting {meeting_id}.",
                decisions=decisions,
                action_items=actions,
                open_risks=risks,
                speakers_detected=speakers,
                overlap_count=overlap_count,
            )

    @staticmethod
    def _offline_extract(
        meeting_id: str,
        transcript: str,
        mode: Literal["raw_baseline", "diarized_structured"],
        model_id: str,
        speakers: list[str],
        overlap_count: int,
    ) -> MeetingIntelligence:
        lines = [ln.strip() for ln in transcript.splitlines() if ln.strip()]
        first_spk = speakers[0] if speakers and mode == "diarized_structured" else "Unattributed"
        second_spk = (
            speakers[1]
            if len(speakers) > 1 and mode == "diarized_structured"
            else first_spk
        )
        sample_quote = lines[0][:90] if lines else "No dialogue lines provided."
        return MeetingIntelligence(
            meeting_id=meeting_id,
            mode=mode,
            model_id=model_id,
            executive_summary=(
                f"Offline analysis of {meeting_id} covering {len(lines)} lines "
                f"in {mode} mode with {overlap_count} detected overlap intervals."
            ),
            decisions=[
                DecisionItem(
                    decision="Proceed with the reviewed design direction discussed in the session.",
                    proposed_by=first_spk,
                    evidence_quote=sample_quote,
                    timestamp_sec=0.0,
                    confidence="high" if mode == "diarized_structured" else "low",
                )
            ],
            action_items=[
                ActionItem(
                    task="Document agreed requirements and share follow-up notes before the next review.",
                    owner=second_spk,
                    due_hint="Next meeting",
                    evidence_quote=sample_quote,
                    timestamp_sec=0.0,
                    overlap_risk=overlap_count > 0,
                )
            ],
            open_risks=[
                OpenRisk(
                    risk="Overlapping dialogue can obscure task ownership without speaker attribution.",
                    raised_by=first_spk,
                    severity="medium",
                    evidence_quote=sample_quote,
                )
            ],
            speakers_detected=speakers,
            overlap_count=overlap_count,
        )
