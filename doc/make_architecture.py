"""Generate clean doc/architecture.excalidraw for Conversation Intelligence & Voice AI."""

from __future__ import annotations

import sys
from pathlib import Path

RENDERER_DIR = Path(__file__).resolve().parents[2] / "scripts" / "excalidraw-render"
sys.path.insert(0, str(RENDERER_DIR))

from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_ORANGE,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)


def build() -> Diagram:
    d = Diagram()
    d.title(
        "Conversation Intelligence & Voice AI — Real AMI Audio to Owner-Attributed Actions",
        "NVIDIA A10G (Whisper + WavLM X-Vector Diarization + MMS-TTS) · AWS Bedrock (Haiku 4.5 + Sonnet 4.6 Judge) · CloudFront + Lambda",
        x=48,
        y=20,
    )

    # Top-Left: Audio Ingest & GPU Speech Pipeline
    d.group(48, 125, 360, 355, "1. Real AMI Audio & GPU Speech (NVIDIA A10G)", color=STROKE_VIOLET)
    d.box(
        "ami_in",
        70,
        165,
        316,
        82,
        "AMI Meeting Corpus (edinburghcstr/ami)\n16 kHz multi-speaker audio windows\nReal turns + acoustic speech overlaps",
        bg=BG_GRAY,
        size=13,
    )
    d.box(
        "stt",
        70,
        270,
        316,
        85,
        "Whisper STT Benchmark (fp16 GPU)\nBaseline: openai/whisper-small.en\nProduction: openai/whisper-large-v3-turbo",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=13,
    )
    d.box(
        "diar",
        70,
        376,
        316,
        85,
        "WavLM X-Vector Diarization (GPU)\nmicrosoft/wavlm-base-plus-sv embeddings\nCosine clustering + overlap detection",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=13,
    )

    # Center: Alignment & Overlap Attribution
    d.group(460, 125, 300, 355, "2. Attribution & Overlap Engine", color=STROKE_BLUE)
    d.box(
        "align",
        482,
        165,
        256,
        130,
        "Speaker-Turn & Overlap Alignment\nMatches Whisper segments to\nWavLM speaker clusters\nTags simultaneous turns [OVERLAP]\nOutputs timestamped dialogue",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=13,
    )
    d.box(
        "der_eval",
        482,
        325,
        256,
        136,
        "Audio & Diarization Telemetry\nWER / CER (jiwer normalized)\nNIST collar-0.25s DER (MS/FA/SC)\nStreaming TTFO · Words/sec · RTF\nMMS-TTS brief latency (TTFA)",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
        size=13,
    )

    # Right: Live AWS Bedrock Extraction & Calibrated Judge
    d.group(812, 125, 388, 355, "3. AWS Bedrock Intelligence & Judge (us-west-2)", color=STROKE_GREEN)
    d.box(
        "extract",
        834,
        165,
        344,
        130,
        "Structured Extractor (Bedrock Converse)\nBefore: Nova Lite (raw unattributed text)\nAfter: Claude Haiku 4.5 + Pydantic v2\nOutputs: decisions · action_items (owner)\nopen_risks · overlap_risk flags",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
        size=13,
    )
    d.box(
        "judge",
        834,
        325,
        344,
        136,
        "Calibrated LLM-as-Judge (Sonnet 4.6)\nGraded vs. ground-truth AMI speakers\nCalibrated on human AMI summaries\nScores: Owner Acc · Decision Recall\nAction Precision · Rubric 1-5",
        bg=BG_ORANGE,
        stroke=STROKE_YELLOW,
        size=13,
    )

    # Bottom: Live CloudFront + Lambda + S3 Production App
    d.group(48, 540, 1152, 175, "4. Live Production Web App & Budget Guard (AWS us-west-2)", color=GRAY)
    d.box(
        "cf",
        70,
        582,
        255,
        112,
        "Amazon CloudFront CDN\nHTTPS edge distribution\n/ -> S3 OAC static UI\n/api/* -> Lambda Origin",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=13,
    )
    d.box(
        "s3",
        355,
        582,
        250,
        112,
        "Private S3 Bucket (OAC)\nWarm Paper Editorial UI\nSpeaker Timeline Explorer\nHydrated results.json",
        bg=BG_GRAY,
        size=13,
    )
    d.box(
        "lmb",
        635,
        582,
        265,
        112,
        "AWS Lambda (Python 3.12)\nconv-intel-ami-api-origin\nGET /api/health, /meetings\nPOST /api/analyze (live)",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=13,
    )
    d.box(
        "guard",
        930,
        582,
        248,
        112,
        "Bedrock Rate-Limit Layer\nportfolio-bedrock-rate-limiter:2\nDynamoDB token-bucket guard\nProtects public API spend",
        bg=BG_RED,
        stroke=RED,
        size=13,
        text_color=RED,
    )

    # Clean non-crossing orthogonal arrows
    d.arrow([(228, 247), (228, 270)], start="ami_in", end="stt", color=STROKE_VIOLET)
    d.arrow([(228, 355), (228, 376)], start="stt", end="diar", color=STROKE_BLUE)
    d.arrow([(386, 312), (434, 312), (434, 210), (482, 210)], start="stt", end="align", label="transcripts", label_at=(396, 250), color=STROKE_VIOLET)
    d.arrow([(386, 418), (446, 418), (446, 255), (482, 255)], start="diar", end="align", label="speaker turns", label_at=(392, 344), color=STROKE_BLUE)
    d.arrow([(610, 295), (610, 325)], start="align", end="der_eval", color=STROKE_YELLOW)
    d.arrow([(738, 230), (834, 230)], start="align", end="extract", label="diarized", label_at=(754, 208), color=STROKE_GREEN)
    d.arrow([(1006, 295), (1006, 325)], start="extract", end="judge", label="Pydantic JSON", label_at=(1014, 302), color=STROKE_GREEN)

    # Bottom production routing arrows
    d.arrow([(325, 638), (355, 638)], start="cf", end="s3", color=STROKE_BLUE)
    d.arrow([(197, 694), (197, 730), (767, 730), (767, 694)], start="cf", end="lmb", label="/api/analyze (POST)", label_at=(430, 708), color=STROKE_VIOLET)
    d.arrow([(900, 638), (930, 638)], start="lmb", end="guard", color=RED)
    d.arrow([(767, 582), (767, 505), (940, 505), (940, 461)], start="lmb", end="judge", label="live Bedrock Converse", label_at=(776, 485), color=STROKE_GREEN)

    return d


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "architecture.excalidraw"
    build().save(str(out))
    print(f"Wrote {out}")
