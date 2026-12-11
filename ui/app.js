/* Conversation Intelligence & Voice AI — Interactive UI Controller */

const SPEAKER_COLORS = {
  "Speaker A": "var(--spk-a)",
  "Speaker B": "var(--spk-b)",
  "Speaker C": "var(--spk-c)",
  "Speaker D": "var(--spk-d)",
  "Speaker E": "var(--spk-e)",
};

const SPEAKER_CLASS = {
  "Speaker A": "spk-a",
  "Speaker B": "spk-b",
  "Speaker C": "spk-c",
  "Speaker D": "spk-d",
  "Speaker E": "spk-e",
};

const PIPELINE_STEPS = [
  {
    badge: "Stage 01 of 06",
    title: "Ingest Real Multi-Speaker AMI Audio",
    desc: "We load real headset recordings from the AMI test split and preserve exact turn timestamps so simultaneous interruptions overlap acoustically.",
    bullets: [
      "12 distinct AMI meetings spanning 26+ minutes of natural design discussions.",
      "Every meeting has 3 to 4 speakers and real overlapping speech spans.",
      "Zero synthetic text or hand-cleaned scripts.",
    ],
    file: "bench/hf_ami_audio_bench.py",
    code: `# Reconstruct continuous 16 kHz audio with real acoustic overlaps
total_samples = int(np.ceil((t1 - t0 + 0.5) * SR))
mixed = np.zeros(total_samples, dtype=np.float32)
for tr in turns_out:
    s_idx = max(0, int(round(tr["start"] * SR)))
    w = tr["wav"]
    e_idx = min(total_samples, s_idx + len(w))
    mixed[s_idx:e_idx] += w[: e_idx - s_idx]`,
  },
  {
    badge: "Stage 02 of 06",
    title: "Gate Quiet Speech with Silero VAD & Transcribe with Whisper",
    desc: "Neural Silero VAD finds quiet speech without fixed loudness cutoffs. Then Whisper large-v3-turbo transcribes every chunk on an NVIDIA A10G.",
    bullets: [
      "Compares openai/whisper-small.en against openai/whisper-large-v3-turbo head to head.",
      "Measures clean WER, overlapping-speech WER, CER, RTF, and 5-second streaming TTFO.",
      "large-v3-turbo cuts errors while running faster per word on GPU.",
    ],
    file: "bench/hf_ami_audio_bench.py",
    code: `# Neural Silero VAD + FP16 Whisper large-v3-turbo on A10G
speech_ts = get_speech_timestamps(
    torch.from_numpy(mixed), vad_model,
    sampling_rate=16000, threshold=0.28, return_seconds=True
)
feats = processor(seg, sampling_rate=16000, return_tensors="pt")
with torch.inference_mode():
    pred_ids = model.generate(feats.input_features.to("cuda", torch.float16),
                              language="en", task="transcribe")`,
  },
  {
    badge: "Stage 03 of 06",
    title: "Cluster Voice Prints with WavLM X-Vectors",
    desc: "Each speech window passes through microsoft/wavlm-base-plus-sv to produce a 512-dimensional voice print, then cosine clustering groups turns by speaker.",
    bullets: [
      "Automatically selects speaker count using silhouette scoring.",
      "Flags secondary overlapping speakers when two centroids score close together.",
      "Evaluated with exact NIST collar-0.25s Diarization Error Rate.",
    ],
    file: "bench/hf_ami_audio_bench.py",
    code: `# Extract L2-normalized 512-d WavLM speaker embeddings
inputs = fe(batch, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
with torch.inference_mode():
    embs = sv_model(**inputs).embeddings.cpu().numpy()
embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)

clusterer = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
speaker_labels = clusterer.fit_predict(embs)`,
  },
  {
    badge: "Stage 04 of 06",
    title: "Bind Words to Speakers and Flag [OVERLAP] Spans",
    desc: "Transcript words align back onto the speaker timeline. Any turn colliding with another voice gets an explicit [OVERLAP] tag before reaching the LLM.",
    bullets: [
      "Keeps raw Whisper-small output intact as the control baseline.",
      "Feeds clean timestamped speaker lines into the structured extractor.",
      "Pure Python implementation runs identically in local FastAPI and AWS Lambda.",
    ],
    file: "src/conv_intel/diarization.py",
    code: `def format_diarized_transcript(turns: list[dict], text_field="whisper_turbo_text") -> str:
    lines = []
    for tr in turns:
        spk = tr.get("diarized_speaker", "Speaker ?")
        ov = " [OVERLAP]" if tr.get("has_overlap") else ""
        lines.append(f"[{tr['start']:04.1f}s-{tr['end']:04.1f}s] {spk}{ov}: {tr[text_field]}")
    return "\\n".join(lines)`,
  },
  {
    badge: "Stage 05 of 06",
    title: "Extract Owned Decisions & Action Items via AWS Bedrock",
    desc: "Claude Haiku 4.5 reads the speaker-attributed dialogue and emits strict Pydantic v2 JSON with verbatim evidence quotes and overlap risk flags.",
    bullets: [
      "Every decision and task must point to an exact speaker label and quote.",
      "Never invents external names when ownership is unclear.",
      "Directly compared against Nova Lite reading the raw unattributed text.",
    ],
    file: "src/conv_intel/schemas.py",
    code: `class ActionItem(BaseModel):
    task: str = Field(min_length=3)
    owner: str = Field(default="Unattributed")
    due_hint: str = Field(default="Next meeting")
    evidence_quote: str = Field(default="")
    timestamp_sec: float | None = Field(default=None, ge=0.0)
    overlap_risk: bool = Field(default=False)`,
  },
  {
    badge: "Stage 06 of 06",
    title: "Score with a Calibrated Judge & Close the Voice Loop",
    desc: "Claude Sonnet 4.6 grades both extraction arms against the human-verified AMI transcript, while MMS-TTS benchmarks spoken recap latency on GPU.",
    bullets: [
      "Judge is calibrated against real AMI human summaries plus corrupted owner anchors.",
      "Tracks Owner Attribution Accuracy, Decision Recall, Precision, and Rubric 1-5.",
      "Measures real Time-to-First-Audio (TTFA) for spoken executive summaries.",
    ],
    file: "src/conv_intel/bedrock_extractor.py",
    code: `score, judge_ms = extractor.judge(
    ground_truth_transcript=gt_transcript,
    extraction=prod_intel,
    judge_model_id="us.anthropic.claude-sonnet-4-6",
)
# Validates owner_attribution_accuracy, decision_recall,
# action_item_precision, evidence_grounding, and hallucinated_owners`,
  },
];

let RESULTS = null;
let MEETINGS = [];
let MEETINGS_MAP = {};
let activeStep = 0;
let autoPlayTimer = null;
let archZoom = 1.0;
let transcriptView = "diarized";
let sourceMode = "ami";
let activeMeeting = null;
let activePlayheadRaf = null;
let exClipRange = { meetingId: "ES2004d", start: 0, end: 22 };
let currentRecapScript = "";
let liveTtsBlobUrl = null;

function formatClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function spkClass(label) {
  return SPEAKER_CLASS[label] || "spk-none";
}

/* Theme toggle */
function initTheme() {
  const btn = document.getElementById("theme-toggle");
  btn.addEventListener("click", () => {
    const html = document.documentElement;
    const dark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", dark ? "light" : "dark");
    btn.textContent = dark ? "Dark Mode" : "Light Mode";
  });
}

/* Interactive pipeline stepper */
function renderPipelineStep(idx) {
  activeStep = (idx + PIPELINE_STEPS.length) % PIPELINE_STEPS.length;
  const step = PIPELINE_STEPS[activeStep];
  document.querySelectorAll(".svg-node").forEach((n) => {
    n.classList.toggle("active", Number(n.dataset.step) === activeStep);
  });
  document.getElementById("walk-badge").textContent = step.badge;
  document.getElementById("walk-title").textContent = step.title;
  document.getElementById("walk-desc").textContent = step.desc;
  document.getElementById("walk-file").textContent = step.file;
  document.getElementById("walk-code").textContent = step.code;
  document.getElementById("walk-bullets").innerHTML = step.bullets
    .map((b) => `<li>${esc(b)}</li>`)
    .join("");
}

function initPipeline() {
  renderPipelineStep(0);
  document.querySelectorAll(".svg-node").forEach((node) => {
    node.addEventListener("click", () => {
      stopAutoPlay();
      renderPipelineStep(Number(node.dataset.step));
    });
  });
  document.getElementById("pipe-prev").addEventListener("click", () => {
    stopAutoPlay();
    renderPipelineStep(activeStep - 1);
  });
  document.getElementById("pipe-next").addEventListener("click", () => {
    stopAutoPlay();
    renderPipelineStep(activeStep + 1);
  });
  document.getElementById("pipe-play").addEventListener("click", () => {
    if (autoPlayTimer) {
      stopAutoPlay();
    } else {
      startAutoPlay();
    }
  });
  startAutoPlay();
}

function startAutoPlay() {
  if (autoPlayTimer) clearInterval(autoPlayTimer);
  document.getElementById("pipe-play").textContent = "Pause Auto-Walk";
  autoPlayTimer = setInterval(() => renderPipelineStep(activeStep + 1), 4800);
}

function stopAutoPlay() {
  if (autoPlayTimer) {
    clearInterval(autoPlayTimer);
    autoPlayTimer = null;
  }
  document.getElementById("pipe-play").textContent = "Resume Auto-Walk";
}

/* Excalidraw zoom */
function initArchZoom() {
  const img = document.getElementById("arch-img");
  const apply = () => {
    img.style.transform = `scale(${archZoom})`;
    document.getElementById("zoom-reset").textContent = `${Math.round(archZoom * 100)}%`;
  };
  document.getElementById("zoom-in").addEventListener("click", () => {
    archZoom = Math.min(1.8, archZoom + 0.15);
    apply();
  });
  document.getElementById("zoom-out").addEventListener("click", () => {
    archZoom = Math.max(0.65, archZoom - 0.15);
    apply();
  });
  document.getElementById("zoom-reset").addEventListener("click", () => {
    archZoom = 1.0;
    apply();
  });
}

/* Render Hero KPIs & §01 Concrete Example */
function renderHeroAndExample() {
  if (!RESULTS) return;
  const stt = RESULTS.audio_benchmark.stt_comparison;
  const small = stt.baseline_whisper_small_en;
  const turbo = stt.production_whisper_large_v3_turbo;
  const diar = RESULTS.audio_benchmark.diarization;
  const tts = RESULTS.audio_benchmark.tts_closing_the_loop;
  const bed = RESULTS.bedrock_extraction_benchmark;
  const before = bed.before_raw_nova_lite;
  const after = bed.after_diarized_haiku_4_5;

  const rawHaiku = bed.before_raw_haiku_4_5;
  const sameDeltas = bed.same_model_diarization_deltas;
  if (rawHaiku && sameDeltas) {
    document.getElementById("kpi-owner").textContent = `${rawHaiku.owner_attribution_acc_pct}% → ${after.owner_attribution_acc_pct}%`;
    document.getElementById("kpi-owner-sub").textContent = `+${sameDeltas.owner_attribution_pp} pp same-model Haiku lift (vs ${before.owner_attribution_acc_pct}% Nova)`;
  } else {
    document.getElementById("kpi-owner").textContent = `${before.owner_attribution_acc_pct}% → ${after.owner_attribution_acc_pct}%`;
    document.getElementById("kpi-owner-sub").textContent = `+${bed.deltas.owner_attribution_pp} pp across ${bed.num_meetings} real AMI meetings`;
  }

  document.getElementById("kpi-wer").textContent = `${small.wer_pct}% → ${turbo.wer_pct}%`;
  document.getElementById("kpi-wer-sub").textContent = `Clean turns ${turbo.clean_wer_pct}% · Overlap ${turbo.overlap_wer_pct}%`;

  document.getElementById("kpi-der").textContent = `${diar.der_pct}% DER`;
  document.getElementById("kpi-der-sub").textContent = `${diar.turn_attribution_acc_pct}% turn accuracy · ${diar.speaker_switch_acc_pct}% switch acc`;

  document.getElementById("kpi-latency").textContent = `${turbo.ttfo_p50_ms} ms`;
  document.getElementById("kpi-latency-sub").textContent = `${turbo.words_per_sec} words/sec · TTS TTFA ${tts.ttfa_p50_ms} ms`;

  // Pin concrete showcase to ES2004d (matches README; crisp speaker-attributed action item)
  const showcaseEval =
    bed.per_meeting.find((x) => x.meeting_id === "ES2004d") || bed.per_meeting[0];
  const showcaseMtg = MEETINGS_MAP[showcaseEval.meeting_id] || MEETINGS[0];
  if (!showcaseMtg) return;

  document.getElementById("ex-meeting-id-bad").textContent = `AMI ${showcaseMtg.meeting_id} · Raw Whisper-small`;
  document.getElementById("ex-meeting-id-good").textContent = `AMI ${showcaseMtg.meeting_id} · Diarized Whisper-turbo`;

  // Pick 6 contiguous turns including at least one overlap
  let startIdx = showcaseMtg.turns.findIndex((t) => t.has_overlap);
  startIdx = Math.max(0, startIdx - 1);
  const snippet = showcaseMtg.turns.slice(startIdx, startIdx + 6);

  // Wire §01 real AMI audio clip player to this exact 6-turn window
  const exStart = snippet[0]?.start ?? 0;
  const exEnd = Math.max(...snippet.map((t) => t.end ?? t.start + 2), exStart + 8);
  exClipRange = { meetingId: showcaseMtg.meeting_id, start: exStart, end: exEnd };
  const exAudio = document.getElementById("ex-audio-player");
  if (exAudio) {
    exAudio.src = `./audio/ami/${encodeURIComponent(showcaseMtg.meeting_id)}.mp3`;
  }
  const exMeta = document.getElementById("ex-audio-meta");
  if (exMeta) {
    exMeta.textContent = `Real AMI ${showcaseMtg.meeting_id} recording · ${exStart.toFixed(1)}s–${exEnd.toFixed(1)}s (${(exEnd - exStart).toFixed(1)}s excerpt)`;
  }

  const rawBlob = snippet.map((t) => t.whisper_small_text || t.ref_text).join(" ");
  document.getElementById("example-raw-box").innerHTML = `<p style="color:var(--ink-muted);">"${esc(rawBlob)}"</p>`;

  document.getElementById("example-diar-box").innerHTML = snippet
    .map((t) => {
      const ov = t.has_overlap ? `<span class="ov-pill">OVERLAP</span>` : "";
      return `<div class="transcript-line">
        <span class="spk-pill ${spkClass(t.diarized_speaker)}">${esc(t.diarized_speaker)}</span>${ov}
        <span class="mono" style="font-size:0.68rem;color:var(--ink-muted);margin-right:0.35rem;">${t.start.toFixed(1)}s</span>
        <span>${esc(t.whisper_turbo_text || t.ref_text)}</span>
      </div>`;
    })
    .join("");

  const bAct = showcaseEval.baseline.extraction.action_items?.[0];
  const pAct =
    showcaseEval.production.extraction.action_items?.find((a) =>
      String(a.owner || "").startsWith("Speaker ")
    ) || showcaseEval.production.extraction.action_items?.[0];
  const bPct = Math.round(showcaseEval.baseline.judge.owner_attribution_accuracy * 100);
  const pPct = Math.round(showcaseEval.production.judge.owner_attribution_accuracy * 100);
  document.getElementById("example-raw-outcome").innerHTML = `
    <strong>Baseline output (${bPct}% owner accuracy):</strong>
    ${bAct ? `"${esc(bAct.task)}" → Owner: <strong>${esc(bAct.owner)}</strong>.` : "Missed owner attribution."}
    Judge rubric: <strong>${showcaseEval.baseline.judge.rubric_quality_1_to_5.toFixed(1)} / 5</strong>.
  `;
  document.getElementById("example-diar-outcome").innerHTML = `
    <strong>Diarized output (${pPct}% owner accuracy):</strong>
    ${pAct ? `"${esc(pAct.task)}" → Owner: <strong>${esc(pAct.owner)}</strong>.` : "Grounded owner attribution."}
    Judge rubric: <strong>${showcaseEval.production.judge.rubric_quality_1_to_5.toFixed(1)} / 5</strong>.
  `;
}

/* Render §04 Benchmarks */
function makeBar(label, valueText, pct, colorClass) {
  const clamped = Math.max(4, Math.min(100, pct));
  const innerText = clamped >= 18 ? esc(valueText) : "";
  return `<div class="bar-row">
    <div class="bar-meta"><span>${esc(label)}</span><span class="mono">${esc(valueText)}</span></div>
    <div class="bar-track"><div class="bar-fill ${colorClass}" style="width:${clamped}%">${innerText}</div></div>
  </div>`;
}

function makeMiniStat(k, v) {
  return `<div class="judge-kv"><div class="judge-k">${esc(k)}</div><div class="judge-v">${esc(v)}</div></div>`;
}

function renderBenchmarks() {
  if (!RESULTS) return;
  const stt = RESULTS.audio_benchmark.stt_comparison;
  const small = stt.baseline_whisper_small_en;
  const turbo = stt.production_whisper_large_v3_turbo;
  const diar = RESULTS.audio_benchmark.diarization;
  const tts = RESULTS.audio_benchmark.tts_closing_the_loop;
  const bed = RESULTS.bedrock_extraction_benchmark;
  const before = bed.before_raw_nova_lite;
  const after = bed.after_diarized_haiku_4_5;
  const cal = RESULTS.judge_calibration;

  document.getElementById("stt-meta").textContent =
    `${RESULTS.audio_benchmark.corpus_summary.total_turns} turns · ${RESULTS.audio_benchmark.corpus_summary.total_window_audio_sec}s AMI audio`;

  document.getElementById("stt-bars").innerHTML = [
    makeBar("Whisper small.en · Overall WER", `${small.wer_pct}%`, small.wer_pct * 2.1, "bar-base"),
    makeBar("Whisper large-v3-turbo · Overall WER", `${turbo.wer_pct}%`, turbo.wer_pct * 2.1, "bar-accent"),
    makeBar("large-v3-turbo · Clean Single-Speaker WER", `${turbo.clean_wer_pct}%`, turbo.clean_wer_pct * 2.1, "bar-pass"),
    makeBar("large-v3-turbo · Overlapping Speech WER", `${turbo.overlap_wer_pct}%`, turbo.overlap_wer_pct * 2.1, "bar-fail"),
  ].join("");

  document.getElementById("stt-ops-grid").innerHTML = [
    makeMiniStat("Turbo TTFO p50", `${turbo.ttfo_p50_ms} ms`),
    makeMiniStat("Turbo Speed", `${turbo.words_per_sec} w/s`),
    makeMiniStat("Turbo RTF", `${turbo.rtf}x`),
  ].join("");

  const diarBars = [];
  if (diar.baseline_energy_vad_der_pct) {
    diarBars.push(
      makeBar(
        "Baseline Fixed Energy VAD · Total DER",
        `${diar.baseline_energy_vad_der_pct}%`,
        diar.baseline_energy_vad_der_pct,
        "bar-base"
      )
    );
  }
  diarBars.push(
    makeBar("Silero Neural VAD + WavLM-SV · Total DER", `${diar.der_pct}%`, diar.der_pct, "bar-accent"),
    makeBar("Missed Speech Component (MS)", `${diar.missed_speech_pct}%`, diar.missed_speech_pct, "bar-amber"),
    makeBar("Speaker Confusion Component (SC)", `${diar.speaker_confusion_pct}%`, diar.speaker_confusion_pct, "bar-fail"),
    makeBar("False Alarm Component (FA)", `${diar.false_alarm_pct}%`, Math.max(diar.false_alarm_pct, 3), "bar-pass")
  );
  document.getElementById("diar-bars").innerHTML = diarBars.join("");

  document.getElementById("diar-ops-grid").innerHTML = [
    makeMiniStat("Turn Attribution", `${diar.turn_attribution_acc_pct}%`),
    makeMiniStat("Speaker Switch", `${diar.speaker_switch_acc_pct}%`),
    makeMiniStat("Diarization RTF", `${diar.diar_rtf}x`),
  ].join("");

  document.getElementById("judge-cal-meta").textContent =
    `Sonnet 4.6 Judge · ${cal.agreement_pct}% Calibration Agreement`;

  const rawHaiku = bed.before_raw_haiku_4_5;
  const bedrockBarItems = [
    makeBar("1. Owner Attribution · Raw + Nova Lite", `${before.owner_attribution_acc_pct}%`, before.owner_attribution_acc_pct, "bar-base"),
  ];
  if (rawHaiku) {
    bedrockBarItems.push(
      makeBar("2. Owner Attribution · Raw + Haiku 4.5 (Model Only)", `${rawHaiku.owner_attribution_acc_pct}%`, rawHaiku.owner_attribution_acc_pct, "bar-amber")
    );
  }
  bedrockBarItems.push(
    makeBar("3. Owner Attribution · Diarized + Haiku 4.5 (Full)", `${after.owner_attribution_acc_pct}%`, after.owner_attribution_acc_pct, "bar-pass"),
    makeBar("Decision Recall · Nova → Raw Haiku → Diarized Haiku", `${before.decision_recall_pct}% → ${rawHaiku ? rawHaiku.decision_recall_pct + "% → " : ""}${after.decision_recall_pct}%`, after.decision_recall_pct, "bar-accent"),
    makeBar("Action-Item Precision · Nova → Raw Haiku → Diarized", `${before.action_item_precision_pct}% → ${rawHaiku ? rawHaiku.action_item_precision_pct + "% → " : ""}${after.action_item_precision_pct}%`, after.action_item_precision_pct, "bar-accent"),
    makeBar("Rubric (1-5) · Nova → Raw Haiku → Diarized Haiku", `${before.rubric_quality_1_to_5} → ${rawHaiku ? rawHaiku.rubric_quality_1_to_5 + " → " : ""}${after.rubric_quality_1_to_5}`, (after.rubric_quality_1_to_5 / 5) * 100, "bar-pass")
  );
  document.getElementById("bedrock-bars").innerHTML = bedrockBarItems.join("");

  document.getElementById("tts-ops-grid").innerHTML = [
    makeMiniStat("TTS First-Audio (p50)", `${tts.ttfa_p50_ms} ms`),
    makeMiniStat("TTS First-Audio (p95)", `${tts.ttfa_p95_ms} ms`),
    makeMiniStat("TTS Real-Time Factor", `${tts.tts_rtf}x`),
    makeMiniStat("Hallucinated Owners", `${before.total_hallucinated_owners} → ${after.total_hallucinated_owners}`),
  ].join("");

  document.getElementById("judge-cal-summary").innerHTML = `
    <strong>Judge Calibration Check (${cal.agreement_pct}% agreement on ${cal.num_calibration_cases} anchors):</strong>
    Claude Sonnet 4.6 was verified against real human AMI summaries paired with corrupted owner swaps before grading any benchmark run.
  `;

  // Per-meeting clickable table
  const smallMap = Object.fromEntries(small.per_meeting.map((x) => [x.meeting_id, x]));
  const turboMap = Object.fromEntries(turbo.per_meeting.map((x) => [x.meeting_id, x]));
  const diarMap = Object.fromEntries(diar.per_meeting.map((x) => [x.meeting_id, x]));

  document.getElementById("meetings-table-body").innerHTML = bed.per_meeting
    .map((m) => {
      const s = smallMap[m.meeting_id] || {};
      const t = turboMap[m.meeting_id] || {};
      const d = diarMap[m.meeting_id] || {};
      const bOwn = Math.round(m.baseline.judge.owner_attribution_accuracy * 100);
      const aOwn = Math.round(m.production.judge.owner_attribution_accuracy * 100);
      return `<tr data-mid="${esc(m.meeting_id)}">
        <td class="mono" style="font-weight:700;">${esc(m.meeting_id)}</td>
        <td class="mono">${m.num_speakers}</td>
        <td class="mono">${m.num_overlap_intervals}</td>
        <td class="mono">${s.wer_pct ?? "--"}%</td>
        <td class="mono" style="color:var(--accent-dark);font-weight:700;">${t.wer_pct ?? "--"}%</td>
        <td class="mono">${d.der_pct ?? "--"}%</td>
        <td class="mono">${d.turn_attribution_acc_pct ?? "--"}%</td>
        <td class="mono">${bOwn}%</td>
        <td class="mono" style="color:var(--pass);font-weight:700;">${aOwn}%</td>
        <td class="mono">${m.baseline.judge.rubric_quality_1_to_5.toFixed(1)} → <strong>${m.production.judge.rubric_quality_1_to_5.toFixed(1)}</strong></td>
      </tr>`;
    })
    .join("");

  document.querySelectorAll("#meetings-table-body tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const mid = tr.dataset.mid;
      setSourceMode("ami");
      document.getElementById("meeting-select").value = mid;
      loadMeetingIntoWorkbench(mid);
      document.getElementById("workbench").scrollIntoView({ behavior: "smooth" });
    });
  });
}

/* §03 Workbench: Timeline, Synchronized Real Audio, Transcript & Live Bedrock Results */
function seekAndPlayMeeting(startSec) {
  const audio = document.getElementById("ami-audio-player");
  if (!audio || !audio.src) return;
  const target = Math.max(0, Number(startSec) || 0);
  const doSeek = () => {
    audio.currentTime = target;
    audio.play().catch(() => {});
  };
  if (audio.readyState >= 1) {
    doSeek();
  } else {
    audio.addEventListener("loadedmetadata", doSeek, { once: true });
    audio.load();
  }
}

function updateAudioSync() {
  const audio = document.getElementById("ami-audio-player");
  const mtg = activeMeeting;
  if (!audio || !mtg) return;
  const dur = Math.max(mtg.window_duration_sec || audio.duration || 60, 1);
  const now = audio.currentTime || 0;
  const pct = Math.max(0, Math.min(100, (now / dur) * 100));

  const badge = document.getElementById("audio-time-badge");
  if (badge) badge.textContent = `${formatClock(now)} / ${formatClock(dur)}`;

  document.querySelectorAll(".lane-playhead").forEach((ph) => {
    ph.style.left = `${pct.toFixed(2)}%`;
    ph.classList.toggle("visible", now > 0 || !audio.paused);
  });

  const activeTurns = mtg.turns.filter((t) => now >= t.start && now <= t.end + 0.15);
  const speakingEl = document.getElementById("audio-now-speaking");
  if (speakingEl) {
    if (activeTurns.length > 0) {
      const uniq = [...new Set(activeTurns.map((t) => t.diarized_speaker))];
      const pills = uniq
        .map((s) => `<span class="spk-pill ${spkClass(s)}">${esc(s)}</span>`)
        .join("");
      const ov = uniq.length > 1 || activeTurns.some((t) => t.has_overlap)
        ? `<span class="ov-pill">OVERLAP</span>`
        : "";
      speakingEl.innerHTML = `Now speaking: ${pills}${ov}`;
    } else if (!audio.paused) {
      speakingEl.textContent = "Pause between speaker turns...";
    } else {
      speakingEl.textContent = "Click Play or any speaker bar / transcript line to listen";
    }
  }

  const activeIds = new Set(activeTurns.map((t) => String(t.turn_idx)));
  let firstMatched = null;
  document.querySelectorAll("#wb-transcript .transcript-line[data-turn-idx]").forEach((el) => {
    const isAct = activeIds.has(el.dataset.turnIdx);
    el.classList.toggle("active-turn", isAct);
    if (isAct && !firstMatched) firstMatched = el;
  });
  if (firstMatched && !audio.paused) {
    const box = document.getElementById("wb-transcript");
    if (box) {
      const top = firstMatched.offsetTop - box.offsetTop;
      if (top < box.scrollTop || top + firstMatched.offsetHeight > box.scrollTop + box.clientHeight) {
        box.scrollTo({ top: Math.max(0, top - 48), behavior: "smooth" });
      }
    }
  }
}

function renderTimeline(mtg) {
  activeMeeting = mtg;
  const dur = Math.max(mtg.window_duration_sec || 60, 1);
  const speakers = [...new Set(mtg.turns.map((t) => t.diarized_speaker))].sort();
  document.getElementById("timeline-meta").textContent =
    `${mtg.meeting_id} · ${dur.toFixed(1)}s window · ${mtg.num_turns} turns · ${mtg.num_overlap_intervals} real acoustic overlaps`;

  const audio = document.getElementById("ami-audio-player");
  if (audio) {
    audio.pause();
    audio.src = `./audio/ami/${encodeURIComponent(mtg.meeting_id)}.mp3`;
    audio.load();
  }
  const trackTag = document.getElementById("audio-track-tag");
  if (trackTag) trackTag.textContent = `AMI ${mtg.meeting_id} · 16 kHz Audio`;
  const badge = document.getElementById("audio-time-badge");
  if (badge) badge.textContent = `00:00.0 / ${formatClock(dur)}`;
  const speakingEl = document.getElementById("audio-now-speaking");
  if (speakingEl) speakingEl.textContent = "Click Play or any speaker bar / transcript line to listen";

  const legendPills = speakers
    .map((s) => `<span class="spk-pill ${spkClass(s)}">${esc(s.replace("Speaker ", ""))}</span>`)
    .join("");
  document.getElementById("timeline-legend").innerHTML = `<span>${legendPills}</span><span class="ov-pill">HATCHED = OVERLAP</span>`;

  const ovOverlays = (mtg.overlap_intervals || [])
    .map((ov) => {
      const left = (ov.start / dur) * 100;
      const width = Math.max(0.8, ((ov.end - ov.start) / dur) * 100);
      return `<div class="lane-ov" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;" title="Overlap ${ov.start}s-${ov.end}s (${ov.speakers.join(' + ')})"></div>`;
    })
    .join("");

  document.getElementById("timeline-lanes").innerHTML = speakers
    .map((spk) => {
      const color = SPEAKER_COLORS[spk] || "var(--accent)";
      const segs = mtg.turns
        .filter((t) => t.diarized_speaker === spk)
        .map((t) => {
          const left = (t.start / dur) * 100;
          const width = Math.max(0.9, ((t.end - t.start) / dur) * 100);
          const title = `Click to play [${t.start.toFixed(1)}s-${t.end.toFixed(1)}s] ${spk}${t.has_overlap ? " [OVERLAP]" : ""}: ${t.whisper_turbo_text || t.ref_text}`;
          return `<div class="lane-seg" data-start="${t.start}" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%;background:${color};" title="${esc(title)}"></div>`;
        })
        .join("");
      return `<div class="lane-row">
        <div class="lane-label">${esc(spk)}</div>
        <div class="lane-track">${segs}${ovOverlays}<div class="lane-playhead"></div></div>
      </div>`;
    })
    .join("");

  document.querySelectorAll("#timeline-lanes .lane-seg").forEach((seg) => {
    seg.addEventListener("click", () => seekAndPlayMeeting(Number(seg.dataset.start)));
  });
}

function renderTranscriptBox(mtg) {
  const box = document.getElementById("wb-transcript");
  if (transcriptView === "raw") {
    const raw = mtg.turns.map((t) => t.whisper_small_text || t.ref_text).join(" ");
    box.innerHTML = `<p style="color:var(--ink-muted);line-height:1.7;">${esc(raw)}</p>`;
  } else {
    box.innerHTML = mtg.turns
      .map((t) => {
        const ov = t.has_overlap ? `<span class="ov-pill">OVERLAP</span>` : "";
        return `<div class="transcript-line clickable" data-turn-idx="${t.turn_idx}" data-start="${t.start}" title="Click to jump audio to ${t.start.toFixed(1)}s">
          <span class="spk-pill ${spkClass(t.diarized_speaker)}">${esc(t.diarized_speaker)}</span>${ov}
          <span class="mono" style="font-size:0.67rem;color:var(--ink-muted);margin-right:0.35rem;">▶ ${t.start.toFixed(1)}s</span>
          <span>${esc(t.whisper_turbo_text || t.ref_text)}</span>
        </div>`;
      })
      .join("");
    box.querySelectorAll(".transcript-line.clickable").forEach((row) => {
      row.addEventListener("click", () => seekAndPlayMeeting(Number(row.dataset.start)));
    });
  }
}

function renderExtractionPanel(payload, label) {
  const ext = payload.extraction;
  const judge = payload.judge;

  document.getElementById("wb-result-badge").textContent =
    ext.mode === "raw_baseline" ? "Before · Raw Baseline Output" : "After · Diarized Pydantic Output";
  document.getElementById("wb-model-meta").textContent = label;
  document.getElementById("wb-summary").textContent = ext.executive_summary || "";

  // Build spoken recap script for closing-the-loop TTS playback
  const topAct =
    (ext.action_items || []).find((a) => String(a.owner || "").startsWith("Speaker ")) ||
    (ext.action_items || [])[0];
  const recapParts = [
    `Executive brief for ${ext.meeting_id || "this meeting"}.`,
    ext.executive_summary || "",
  ];
  if (topAct) {
    recapParts.push(`Top action item assigned to ${topAct.owner}: ${topAct.task}.`);
  }
  currentRecapScript = recapParts.filter(Boolean).join(" ").slice(0, 900);

  const ttsAudio = document.getElementById("tts-audio-player");
  const ttsStatus = document.getElementById("tts-status");
  if (ttsAudio && ext.meeting_id && MEETINGS_MAP[ext.meeting_id] && !String(label).startsWith("LIVE AWS")) {
    ttsAudio.pause();
    ttsAudio.src = `./audio/tts/${encodeURIComponent(ext.meeting_id)}_summary.mp3`;
    ttsAudio.load();
    if (ttsStatus) ttsStatus.textContent = `Pre-synthesized recap · AMI ${ext.meeting_id} (AWS Polly Neural)`;
  } else if (ttsStatus && String(label).startsWith("LIVE AWS")) {
    ttsStatus.textContent = "Click Synthesize Live Recap to voice this fresh extraction";
  }

  if (judge) {
    document.getElementById("wb-judge-strip").innerHTML = [
      makeMiniStat("Owner Acc", `${Math.round(judge.owner_attribution_accuracy * 100)}%`),
      makeMiniStat("Decision Recall", `${Math.round(judge.decision_recall * 100)}%`),
      makeMiniStat("Action Precision", `${Math.round(judge.action_item_precision * 100)}%`),
      makeMiniStat("Rubric (1-5)", `${Number(judge.rubric_quality_1_to_5).toFixed(1)} / 5`),
    ].join("");
    document.getElementById("wb-judge-rationale").textContent = judge.rationale ? `Judge: "${judge.rationale}"` : "";
  } else {
    document.getElementById("wb-judge-strip").innerHTML = "";
    document.getElementById("wb-judge-rationale").textContent = "";
  }

  document.getElementById("wb-decisions").innerHTML =
    (ext.decisions || [])
      .map(
        (d) => `<div class="intel-item">
          <div class="intel-meta">
            <span class="spk-pill ${spkClass(d.proposed_by)}">${esc(d.proposed_by)}</span>
            <span class="tag tag-accent">${esc(d.confidence || "high")}</span>
          </div>
          <div><strong>${esc(d.decision)}</strong></div>
          ${d.evidence_quote ? `<div class="quote-line">"${esc(d.evidence_quote)}"</div>` : ""}
        </div>`
      )
      .join("") || `<p style="font-size:0.84rem;color:var(--ink-muted);">No decisions extracted.</p>`;

  document.getElementById("wb-actions").innerHTML =
    (ext.action_items || [])
      .map(
        (a) => `<div class="intel-item">
          <div class="intel-meta">
            <span class="spk-pill ${spkClass(a.owner)}">Owner: ${esc(a.owner)}</span>
            <span class="tag tag-teal">${esc(a.due_hint || "Unspecified")}</span>
            ${a.overlap_risk ? `<span class="ov-pill">OVERLAP RISK</span>` : ""}
          </div>
          <div><strong>${esc(a.task)}</strong></div>
          ${a.evidence_quote ? `<div class="quote-line">"${esc(a.evidence_quote)}"</div>` : ""}
        </div>`
      )
      .join("") || `<p style="font-size:0.84rem;color:var(--ink-muted);">No action items extracted.</p>`;

  document.getElementById("wb-risks").innerHTML =
    (ext.open_risks || [])
      .map(
        (r) => `<div class="intel-item">
          <div class="intel-meta">
            <span class="spk-pill ${spkClass(r.raised_by)}">${esc(r.raised_by)}</span>
            <span class="tag tag-amber">${esc(r.severity || "medium")}</span>
          </div>
          <div>${esc(r.risk)}</div>
        </div>`
      )
      .join("") || `<p style="font-size:0.84rem;color:var(--ink-muted);">No open risks flagged.</p>`;

  document.getElementById("wb-raw-json").textContent = JSON.stringify(payload, null, 2);
}

function loadMeetingIntoWorkbench(mid) {
  const mtg = MEETINGS_MAP[mid];
  if (!mtg) return;
  renderTimeline(mtg);
  renderTranscriptBox(mtg);

  const mode = document.getElementById("mode-select").value;
  const evalRec = RESULTS?.bedrock_extraction_benchmark?.per_meeting?.find((x) => x.meeting_id === mid);
  if (evalRec) {
    const arm = mode === "raw_baseline" ? evalRec.baseline : evalRec.production;
    renderExtractionPanel(
      { extraction: arm.extraction, judge: arm.judge, model_id: arm.model_id, latency_ms: arm.latency_ms },
      `Recorded AMI Benchmark · ${arm.model_id} (${arm.latency_ms} ms)`
    );
  }
}

function setSourceMode(mode) {
  sourceMode = mode;
  document.getElementById("src-ami-btn").classList.toggle("active", mode === "ami");
  document.getElementById("src-custom-btn").classList.toggle("active", mode === "custom");
  document.getElementById("custom-input-wrap").style.display = mode === "custom" ? "block" : "none";
  document.getElementById("meeting-select").disabled = mode === "custom";
}

async function runLiveAnalysis() {
  const btn = document.getElementById("run-analyze-btn");
  const status = document.getElementById("wb-status");
  const mode = document.getElementById("mode-select").value;

  const body = { mode, run_judge: true };
  if (sourceMode === "custom") {
    const txt = document.getElementById("custom-transcript").value.trim();
    if (!txt) {
      status.textContent = "Please paste a transcript before running live extraction.";
      return;
    }
    body.transcript_text = txt;
  } else {
    body.meeting_id = document.getElementById("meeting-select").value;
  }

  btn.disabled = true;
  btn.textContent = "Running Live AWS Bedrock...";
  status.textContent = "Calling /api/analyze -> AWS Bedrock extraction + Sonnet 4.6 judge...";

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(`Live API unavailable (HTTP ${resp.status})`);
    }
    if (!resp.ok) {
      throw new Error(data.error || data.detail || `Live API error (HTTP ${resp.status})`);
    }
    renderExtractionPanel(
      data,
      `LIVE AWS Bedrock · ${data.model_id} (${data.latency_ms} ms) + Judge (${data.judge_latency_ms} ms)`
    );
    status.textContent = `Live AWS Bedrock completed in ${data.latency_ms} ms (Judge: ${data.judge_latency_ms} ms).`;
  } catch (err) {
    status.textContent = `Live request notice: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Extract Decisions & Owners Live (Bedrock)";
  }
}

async function pingHealth() {
  const pill = document.getElementById("runtime-pill");
  try {
    const r = await fetch("/api/health");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    pill.innerHTML = `<span class="pulse-dot"></span> Live AWS Bedrock API · ${d.ami_meetings_loaded || 12} AMI Meetings Ready`;
  } catch {
    pill.innerHTML = `<span class="pulse-dot" style="background:var(--amber);"></span> Recorded AMI Benchmark Explorer`;
  }
}

async function initData() {
  pingHealth();
  try {
    const [resResp, mtgResp] = await Promise.all([
      fetch("./data/results.json"),
      fetch("./data/ami_meetings.jsonl"),
    ]);
    if (!resResp.ok || !mtgResp.ok) {
      throw new Error(`Benchmark assets returned HTTP ${resResp.status}/${mtgResp.status}`);
    }
    RESULTS = await resResp.json();
    const lines = (await mtgResp.text()).split("\n").filter((l) => l.trim());
    MEETINGS = lines.map((l) => JSON.parse(l));
    MEETINGS_MAP = Object.fromEntries(MEETINGS.map((m) => [m.meeting_id, m]));

    const select = document.getElementById("meeting-select");
    select.innerHTML = MEETINGS.map(
      (m) =>
        `<option value="${esc(m.meeting_id)}">${esc(m.meeting_id)} — ${m.num_speakers} speakers, ${m.num_turns} turns, ${m.num_overlap_intervals} overlaps (${m.window_duration_sec.toFixed(0)}s)</option>`
    ).join("");

    renderHeroAndExample();
    renderBenchmarks();

    if (MEETINGS.length > 0) {
      loadMeetingIntoWorkbench(MEETINGS[0].meeting_id);
    }
  } catch (err) {
    document.getElementById("wb-status").textContent = `Failed to load benchmark data: ${err.message}`;
    ["kpi-owner-sub", "kpi-wer-sub", "kpi-der-sub", "kpi-latency-sub"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.textContent = "Benchmark data unavailable";
    });
  }
}

async function synthesizeLiveRecap() {
  const btn = document.getElementById("speak-live-btn");
  const status = document.getElementById("tts-status");
  const ttsAudio = document.getElementById("tts-audio-player");
  if (!currentRecapScript) return;

  btn.disabled = true;
  btn.textContent = "Synthesizing...";
  if (status) status.textContent = "Calling /api/tts -> AWS Polly Neural (Joanna)...";

  try {
    const resp = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: currentRecapScript, voice_id: "Joanna" }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.audio_base64) {
      throw new Error(data.error || data.detail || `HTTP ${resp.status}`);
    }
    const raw = atob(data.audio_base64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    const blob = new Blob([bytes], { type: data.content_type || "audio/mpeg" });
    if (liveTtsBlobUrl) URL.revokeObjectURL(liveTtsBlobUrl);
    liveTtsBlobUrl = URL.createObjectURL(blob);
    ttsAudio.src = liveTtsBlobUrl;
    ttsAudio.load();
    ttsAudio.play().catch(() => {});
    if (status) status.textContent = `Live AWS Polly Neural (${data.voice_id}) · ${data.latency_ms} ms`;
  } catch (err) {
    if (status) status.textContent = `Live TTS notice: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Synthesize Live Recap";
  }
}

function initAudioEvents() {
  const amiAudio = document.getElementById("ami-audio-player");
  if (amiAudio) {
    const tick = () => {
      updateAudioSync();
      if (!amiAudio.paused && !amiAudio.ended) {
        activePlayheadRaf = requestAnimationFrame(tick);
      }
    };
    amiAudio.addEventListener("play", () => {
      if (activePlayheadRaf) cancelAnimationFrame(activePlayheadRaf);
      tick();
    });
    amiAudio.addEventListener("pause", () => {
      if (activePlayheadRaf) cancelAnimationFrame(activePlayheadRaf);
      updateAudioSync();
    });
    amiAudio.addEventListener("timeupdate", updateAudioSync);
    amiAudio.addEventListener("seeked", updateAudioSync);
  }

  const exBtn = document.getElementById("ex-play-btn");
  const exAudio = document.getElementById("ex-audio-player");
  if (exBtn && exAudio) {
    let stopAtEnd = false;
    exBtn.addEventListener("click", () => {
      if (!exAudio.paused) {
        exAudio.pause();
        stopAtEnd = false;
        exBtn.textContent = "Play 6-Turn ES2004d Voices";
        return;
      }
      const playWindow = () => {
        stopAtEnd = true;
        exAudio.currentTime = exClipRange.start;
        exAudio.play().catch(() => {});
        exBtn.textContent = "Pause ES2004d Excerpt";
      };
      if (exAudio.readyState >= 1) {
        playWindow();
      } else {
        exAudio.addEventListener("loadedmetadata", playWindow, { once: true });
        exAudio.load();
      }
    });
    exAudio.addEventListener("timeupdate", () => {
      if (stopAtEnd && exAudio.currentTime >= exClipRange.end) {
        exAudio.pause();
        stopAtEnd = false;
        exBtn.textContent = "Play 6-Turn ES2004d Voices";
      }
    });
    exAudio.addEventListener("pause", () => {
      exBtn.textContent = "Play 6-Turn ES2004d Voices";
    });
  }

  const speakBtn = document.getElementById("speak-live-btn");
  if (speakBtn) {
    speakBtn.addEventListener("click", synthesizeLiveRecap);
  }
}

function initWorkbenchEvents() {
  document.getElementById("meeting-select").addEventListener("change", (e) => {
    loadMeetingIntoWorkbench(e.target.value);
  });
  document.getElementById("mode-select").addEventListener("change", () => {
    if (sourceMode === "ami") {
      loadMeetingIntoWorkbench(document.getElementById("meeting-select").value);
    }
  });
  document.getElementById("view-diar-btn").addEventListener("click", () => {
    transcriptView = "diarized";
    document.getElementById("view-diar-btn").classList.add("active");
    document.getElementById("view-raw-btn").classList.remove("active");
    const mtg = MEETINGS_MAP[document.getElementById("meeting-select").value];
    if (mtg) renderTranscriptBox(mtg);
  });
  document.getElementById("view-raw-btn").addEventListener("click", () => {
    transcriptView = "raw";
    document.getElementById("view-raw-btn").classList.add("active");
    document.getElementById("view-diar-btn").classList.remove("active");
    const mtg = MEETINGS_MAP[document.getElementById("meeting-select").value];
    if (mtg) renderTranscriptBox(mtg);
  });
  document.getElementById("src-ami-btn").addEventListener("click", () => setSourceMode("ami"));
  document.getElementById("src-custom-btn").addEventListener("click", () => setSourceMode("custom"));
  document.getElementById("run-analyze-btn").addEventListener("click", runLiveAnalysis);
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initPipeline();
  initArchZoom();
  initAudioEvents();
  initWorkbenchEvents();
  initData();
});
