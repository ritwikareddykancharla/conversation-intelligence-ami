"""Pydantic v2 schemas for Conversation Intelligence & Voice AI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SpeakerTurn(BaseModel):
    """A single timestamped utterance from a meeting transcript."""

    turn_idx: int = Field(ge=0)
    speaker_id: str = Field(default="UNKNOWN")
    speaker_label: str = Field(description="Ground-truth canonical speaker label (e.g., Speaker A)")
    diarized_speaker: str = Field(
        default="Unattributed",
        description="Machine-predicted speaker label from WavLM X-Vector diarization",
    )
    diarized_correct: bool | None = None
    start: float = Field(ge=0.0, description="Turn start offset in seconds")
    end: float = Field(ge=0.0, description="Turn end offset in seconds")
    duration_sec: float = Field(ge=0.0)
    has_overlap: bool = False
    ref_text: str = ""
    whisper_small_text: str = ""
    whisper_turbo_text: str = ""


class OverlapInterval(BaseModel):
    """Time span where two or more speakers talk simultaneously."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    speakers: list[str] = Field(default_factory=list)


class DecisionItem(BaseModel):
    """A concrete decision agreed during the meeting."""

    decision: str = Field(min_length=3, description="Concise statement of what was decided")
    proposed_by: str = Field(
        default="Unattributed",
        description="Speaker label who proposed or confirmed the decision",
    )
    evidence_quote: str = Field(
        default="",
        description="Short verbatim snippet from the transcript grounding this decision",
    )
    timestamp_sec: float | None = Field(default=None, ge=0.0)
    confidence: Literal["high", "medium", "low"] = "high"


class ActionItem(BaseModel):
    """A concrete follow-up task with an explicit owner."""

    task: str = Field(min_length=3, description="Actionable next step")
    owner: str = Field(
        default="Unattributed",
        description="Explicit speaker label who owns the task, or 'Unattributed' if absent",
    )
    due_hint: str = Field(
        default="Next meeting",
        description="Timeline cue mentioned in the transcript, or 'Unspecified'",
    )
    evidence_quote: str = Field(default="")
    timestamp_sec: float | None = Field(default=None, ge=0.0)
    overlap_risk: bool = Field(
        default=False,
        description="True when the commitment occurred during overlapping speech",
    )


class OpenRisk(BaseModel):
    """An unresolved blocker, disagreement, or open design question."""

    risk: str = Field(min_length=3)
    raised_by: str = Field(default="Unattributed")
    severity: Literal["high", "medium", "low"] = "medium"
    evidence_quote: str = Field(default="")


class MeetingIntelligence(BaseModel):
    """Structured meeting intelligence payload extracted from a transcript."""

    meeting_id: str
    mode: Literal["raw_baseline", "diarized_structured"] = "diarized_structured"
    model_id: str = ""
    executive_summary: str = Field(min_length=10)
    decisions: list[DecisionItem] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_risks: list[OpenRisk] = Field(default_factory=list)
    speakers_detected: list[str] = Field(default_factory=list)
    overlap_count: int = Field(default=0, ge=0)


class JudgeScore(BaseModel):
    """Calibrated LLM-as-Judge evaluation rubric for a meeting extraction."""

    owner_attribution_accuracy: float = Field(ge=0.0, le=1.0)
    decision_recall: float = Field(ge=0.0, le=1.0)
    action_item_precision: float = Field(ge=0.0, le=1.0)
    rubric_quality_1_to_5: float = Field(ge=1.0, le=5.0)
    evidence_grounding: float = Field(ge=0.0, le=1.0)
    hallucinated_owners: int = Field(default=0, ge=0)
    rationale: str = Field(default="")


class AnalyzeRequest(BaseModel):
    """API request to analyze an AMI meeting or custom multi-speaker transcript."""

    meeting_id: str | None = None
    transcript_text: str | None = None
    mode: Literal["diarized_structured", "raw_baseline"] = "diarized_structured"
    run_judge: bool = True


class AnalyzeResponse(BaseModel):
    """API response with structured extraction, optional judge score, and latency."""

    meeting_id: str
    mode: str
    model_id: str
    judge_model_id: str | None = None
    live_bedrock: bool = True
    latency_ms: float
    judge_latency_ms: float | None = None
    extraction: MeetingIntelligence
    judge: JudgeScore | None = None
    transcript_preview: str = ""


class TtsRequest(BaseModel):
    """API request to synthesize a spoken executive recap via AWS Polly Neural."""

    text: str = Field(min_length=3, max_length=900)
    voice_id: Literal["Joanna", "Matthew", "Danielle", "Gregory"] = "Joanna"
