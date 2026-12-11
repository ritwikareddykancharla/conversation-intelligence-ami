# Turning Messy Multi-Speaker Meetings Into Owned Action Items

**Live Interactive Workbench:** [https://d2fu4szh07y9os.cloudfront.net/](https://d2fu4szh07y9os.cloudfront.net/) · **GPU Benchmark Artifacts:** [`ritwika96/ami-conv-intel-results`](https://huggingface.co/datasets/ritwika96/ami-conv-intel-results)

Four engineers sit in a room debating a product design. People interrupt each other, finish each other's sentences, and volunteer for follow-up tasks mid-argument.

Run that recording through standard speech-to-text, and you get a readable wall of words with one fatal flaw. Nobody knows who actually owns the action items.

This project pairs GPU speech recognition with neural speaker diarization and strict schema extraction on real multi-speaker recordings from the **AMI Meeting Corpus** (`edinburghcstr/ami`).

![Conversation Intelligence Architecture](doc/architecture.svg)

---

## Why Raw Meeting Transcripts Lose Who Owns What

Before looking at accuracy tables, look at what happened on real AMI meeting `ES2004d` when we fed raw speech-to-text into an LLM versus a speaker-attributed transcript.

**Before (Raw Whisper-small + Amazon Nova Lite):**
- Transcript arrived as one continuous block with zero speaker labels and no overlap markers.
- The LLM emitted a generic owner (`"Product Development Team"`) and missed who confirmed the prototype approval.
- Calibrated judge score: **20% owner attribution accuracy**, **2.0 / 5 rubric quality**.

**After (Silero VAD + WavLM-SV Diarization + Whisper large-v3-turbo + Claude Haiku 4.5):**
- Each line carried exact timestamps, a predicted speaker cluster (`Speaker A`–`Speaker E`), and explicit `[OVERLAP]` flags whenever two voices collided.
- Claude Haiku 4.5 bound the prototype communication task directly to **`Speaker A`** at `113.3s` with a verbatim quote (`"Well, I hope that's clear to the team"`).
- Calibrated judge score: **90% owner attribution accuracy**, **3.5 / 5 rubric quality**.

On meeting `IS1009a`, the raw baseline fabricated an owner (`"Engineering Team"`) and an imaginary `"2 weeks"` deadline. The diarized pipeline flagged `overlap_risk: true` at `87.7s` where two speakers talked over each other and lifted owner attribution from **0% to 90%**.

---

## How the Pipeline Works

Every AMI meeting runs through six decoupled stages:

1. **Audio ingest:** Loads 12 real AMI test meetings (446 turns, 26.1 minutes of audio, 232 acoustic overlaps).
2. **Speech gating & transcription:** Gates quiet speech with Silero VAD and transcribes audio in FP16 on an NVIDIA A10G.
3. **Speaker diarization:** Clusters 512-dimensional WavLM X-Vector voice prints and detects simultaneous speakers.
4. **Overlap-aware alignment:** Binds words back onto predicted speaker turns and tags cross-talk with `[OVERLAP]`.
5. **Typed Bedrock extraction:** Enforces strict Pydantic v2 JSON for decisions, owned action items, and open risks.
6. **Calibrated judge & spoken recap:** Scores both arms against human-verified speakers and benchmarks GPU TTS recap latency.

---

## Plain-English Metric Guide

- **WER (Word Error Rate):** Share of spoken words substituted, deleted, or inserted by speech-to-text. Lower is better.
- **DER (Diarization Error Rate):** Share of speech time missed, falsely detected, or assigned to the wrong speaker (standard 0.25-second boundary collar). Lower is better.
- **TTFO (Time-to-First-Output):** Milliseconds from receiving a 5-second audio chunk until the first words arrive.
- **TTFA (Time-to-First-Audio):** Milliseconds to synthesize the first playable spoken sentence of the meeting recap via TTS.

---

## Real AMI Benchmark Results

All audio benchmarks ran on a cloud **NVIDIA A10G GPU** via Hugging Face Jobs (Job ID `6b1b698e1d2c2e31c0b43616`, raw outputs archived at [`ritwika96/ami-conv-intel-results`](https://huggingface.co/datasets/ritwika96/ami-conv-intel-results)). All extraction and judge evaluations ran live on **AWS Bedrock (`us-west-2`)** and are stored in [`bench/results/results.json`](bench/results/results.json).

### 1. Speech-to-Text Comparison (NVIDIA A10G · 446 Real AMI Turns)

| Metric | `openai/whisper-small.en` (Baseline) | `openai/whisper-large-v3-turbo` (Production) | Delta |
| :--- | ---: | ---: | ---: |
| **Overall WER** | 30.98% | **28.34%** | -2.64 pp (-8.5% rel) |
| **Clean Single-Speaker WER** | 21.07% | **17.81%** | -3.26 pp |
| **Overlapping Speech WER** | 37.61% | **35.37%** | -2.24 pp |
| **Character Error Rate (CER)** | 23.36% | **21.11%** | -2.25 pp |
| **Streaming TTFO (p50)** | 188.7 ms | **136.1 ms** | 27.9% faster |
| **Throughput** | 69.1 words/sec | **88.1 words/sec** | 27.5% faster |
| **Real-Time Factor (RTF)** | 0.0419x | **0.0349x** | 28.6x real-time |

Switching to `whisper-large-v3-turbo` reduced word errors across both clean and overlapping turns while cutting first-word latency by **28%** on A10G.

### 2. Speaker Diarization & Closing-the-Loop TTS (NVIDIA A10G)

| Stage / Metric | Measured Value (`Silero VAD + microsoft/wavlm-base-plus-sv`) | Reference / Notes |
| :--- | ---: | :--- |
| **Total DER (collar 0.25s)** | **33.67%** | Down from **86.75%** fixed-energy single-speaker baseline |
| **Missed Speech (MS)** | **8.92%** | Low speech drop on quiet AMI headset channels |
| **False Alarm (FA)** | 9.77% | Trade-off from lowering Silero threshold to 0.28 |
| **Speaker Confusion (SC)** | 14.98% | Dominant remaining error during fast cross-talk |
| **Clean vs. Overlap DER** | **31.63%** clean · 41.66% overlap | +10.03 pp penalty when two voices collide |
| **Turn Attribution Accuracy** | **72.0%** (66.4% on overlap turns) | Evaluated across all 446 real AMI turns |
| **Speaker-Switch Accuracy** | **70.4%** | Correct speaker change detection across adjacent turns |
| **Diarization RTF** | **0.0210x** | 47x faster than real time on A10G |
| **Spoken Brief TTS (`facebook/mms-tts-eng`)** | **45.4 ms TTFA p50** (69.2 ms p95) | 0.0101x RTF (99x faster than real time) |

### 3. Controlled 3-Arm Extraction Ablation & Calibrated Judge Scores (Live AWS Bedrock · 12 AMI Meetings)

Graded by `us.anthropic.claude-sonnet-4-6` against ground-truth human AMI speaker transcripts. Judge calibration on 8 anchors from `TanveerAman/AMI-Corpus-Text-Summarization` achieved **75.0% strict agreement** (all 4 corrupted-owner anchors caught at 1.0/5 rubric and 0.0 owner accuracy).

To separate **LLM model quality** from **speech + diarization engineering**, we ran a third same-model isolation arm feeding the exact same raw `whisper-small.en` transcript into `Claude Haiku 4.5`:

| Metric | 1. Raw `small.en` + `Nova Lite` | 2. Raw `small.en` + `Claude Haiku 4.5` (Model Only) | 3. Diarized `turbo` + `Claude Haiku 4.5` (Full Pipeline) | Same-Model Diarization Lift (3 vs. 2) |
| :--- | ---: | ---: | ---: | ---: |
| **Owner Attribution Accuracy** | 1.7% | 8.3% | **64.3%** | **+56.0 pp** |
| **Decision Recall** | 49.6% | 65.0% | **67.1%** | **+2.1 pp** |
| **Action-Item Precision** | 36.9% | **60.6%** | 58.1% | -2.5 pp |
| **Evidence Grounding** | 46.7% | 69.6% | **71.5%** | **+1.9 pp** |
| **Rubric Quality (1–5)** | 1.88 / 5 | 2.29 / 5 | **3.08 / 5** | **+0.79** |

Upgrading the LLM alone (`Nova Lite` → `Claude Haiku 4.5`) drove most of the gain in decision recall (+15.4 pp) and action-item precision (+23.7 pp), but left owner attribution stuck at **8.3%**. Adding Silero VAD + WavLM-SV diarization + `whisper-large-v3-turbo` on the **identical** Claude Haiku 4.5 model delivered the **+56.0 pp jump in owner attribution** and **+0.79 gain in rubric quality**.

---

## Where Voice Pipelines Still Break

- **Overlapping speech doubles recognition errors:** Even `whisper-large-v3-turbo` jumps from **17.81% WER** on clean turns to **35.37% WER** during cross-talk. Flagging `overlap_risk: true` lets reviewers double-check tasks spoken over interruptions.
- **Speaker-count collapse propagates downstream:** On `EN2002d`, clustering collapsed 4 speakers into 2 clusters (33.3% speaker-switch accuracy), which capped downstream owner attribution at 25% even with Claude Haiku 4.5.
- **Short backchannels under one second:** Quick interjections (`"yeah"`, `"right"`) carry too few voiced frames for reliable x-vector clustering.
- **Cluster IDs are not corporate names:** Diarization yields consistent cluster IDs (`Speaker A`–`Speaker E`). Mapping them to real employees belongs in a separate calendar/directory join step so the LLM never fabricates names.

---

## Quickstart & Local Verification

### Run Offline Tests & Lint (Zero Network Required)

```bash
uv sync --extra dev
CONV_INTEL_OFFLINE=1 uv run pytest -v
uv run ruff check src backend tests
```

### Start the Local Web Workbench & API

```bash
# Offline stub mode (no AWS credentials needed)
CONV_INTEL_OFFLINE=1 uv run uvicorn conv_intel.api:app --reload --port 8000

# Live AWS Bedrock mode (requires AWS credentials with bedrock:Converse)
AWS_REGION=us-west-2 uv run uvicorn conv_intel.api:app --reload --port 8000
```

### Reproduce the Cloud GPU & Bedrock Benchmarks

```bash
# 1. Run real NVIDIA A10G audio benchmark on Hugging Face Jobs
hf jobs uv run --flavor a10g-small --timeout 20m --secrets HF_TOKEN bench/hf_ami_audio_bench.py

# 2. Run live AWS Bedrock Before vs. After + Calibrated Sonnet 4.6 Judge
AWS_REGION=us-west-2 uv run python bench/run_bedrock_eval.py
```

### Deploy to AWS

```bash
chmod +x scripts/deploy_cloudfront.sh
./scripts/deploy_cloudfront.sh
```

---

## Project Layout

```text
conversation-intelligence-ami/
├── bench/
│   ├── hf_ami_audio_bench.py     # NVIDIA A10G GPU benchmark (Whisper + Silero + WavLM-SV + MMS-TTS)
│   ├── run_bedrock_eval.py       # Live AWS Bedrock Before vs. After + Sonnet 4.6 Judge calibration
│   └── results/                  # Real AMI GPU + Bedrock JSON/JSONL artifacts
├── src/conv_intel/
│   ├── schemas.py                # Strict Pydantic v2 models (decisions, action_items, risks, judge)
│   ├── diarization.py            # Transcript formatting, overlap detection, collar-0.25s DER
│   ├── bedrock_extractor.py      # AWS Bedrock Converse client + calibrated LLM judge
│   ├── corpus.py                 # Real AMI corpus & benchmark loader
│   └── api.py                    # FastAPI app serving /api/* and ui/
├── backend/lambda_handler.py     # AWS Lambda Function URL handler (rate-limiter protected)
├── doc/
│   ├── make_architecture.py      # Excalidraw blueprint generator
│   └── architecture.svg          # Rendered architecture diagram
├── ui/                           # Warm Paper Editorial web workbench & benchmark explorer
├── scripts/deploy_cloudfront.sh  # S3 OAC + Lambda Function URL + CloudFront deployment
└── tests/                        # 18 offline pytest unit & API tests
```
