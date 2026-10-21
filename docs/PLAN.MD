# BhaavSetu — Implementation Plan (Phase 1, with Phase 2 hooks)

---

## 0. Ground rules

**One hypothesis at a time.** Phase 1 exists to produce three artefacts: (1) the rate–distortion curve, (2) the conflict-set result showing the LLM uses z, (3) the distillation-vs-curve comparison. Everything else is scaffolding.

**Freeze early, freeze often.** Cache everything that is computed by a frozen model (transcripts, encoder features, mels, judge scores on ground-truth audio). Training loops should only touch trainable parameters and cached tensors.

**Repo skeleton** (create in week 1; AI tools generate boilerplate from this):

```
bhaavsetu/
  PLAN.md                 # this file
  EXPERIMENTS.md          # running log: date, config hash, result, decision (incl. negatives)
  LICENSES.md             # one line per model/dataset (10 min, keep it)
  configs/                # hydra/omegaconf yaml: data/, model/, train/, eval/
  data/
    manifests/            # jsonl: {id, wav, text, speaker, style, lang, split, dur}
    cache/                # whisper_enc/, wavlm/, mel/, tokens/  (fp16 .npy or safetensors)
  bhaavsetu/
    data/      (manifest builders, datasets, collators)
    features/  (whisper_encoder.py, wavlm.py, mel.py)
    models/    (para_encoder.py, soft_prompt.py, tts_cond.py, distill.py)
    train/     (stage1_recon.py, stage2_llm.py, stage3_distill.py)
    eval/      (wer.py, utmos.py, sim.py, emotion.py, prosody.py, rate.py, judge.py, latency.py)
    serve/     (cascade.py, pipeline.py, fastrtc_app.py)
  scripts/     (download_*.sh, precompute_*.py, sweep_beta.py, make_figures.py)
  tests/       (overfit_one_batch.py, toy_2d_flow.py, kl_sanity.py, sampler_recovers_gaussian.py)
  reports/     w01.md … w08.md
```

**Tagging.** `git tag w0N-<name>` every Friday. The weekly report links the tag.

**Tracking.** Weights & Biases (or MLflow) project `bhaavsetu`; every run logs config hash, KL rate, and eval metrics so the curve can be regenerated from the run table.

**Compute budget.** ~300–400 H100-hours total for Phase 1; no single run > 60 H100-hours before week 5. Keep one GPU for training, one for evaluation/serving where possible.

---

## 1. Fixed design decisions (defaults; change only with a logged reason)

| Decision                | Default                                                                                                                                                                           | Why                                                                                                                     |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Sample rate / mel       | 24 kHz, 100-bin mel, hop 256 (F5-TTS convention)                                                                                                                                  | Reuse F5-TTS + Vocos unchanged                                                                                          |
| ASR                     | `faster-whisper` large-v3 (int8_float16)                                                                                                                                          | Streaming-capable, strong on English and Hindi                                                                          |
| Acoustic features h     | Whisper-large-v3 **encoder** last hidden states (1280-d, 50 Hz) **and** WavLM-large layer 12 (1024-d, 50 Hz), cached both; start experiments with WavLM                           | WavLM mid-layers carry prosody/emotion better; Whisper features are "free" if you already run Whisper. Ablate in week 3 |
| Paralinguistic latent z | d = 16 by default; sweep d ∈ {4, 8, 16, 32} once                                                                                                                                  | Small enough to be "a few nats", big enough not to bottleneck by dimension                                              |
| Prior p(z)              | 𝒩(0, I)                                                                                                                                                                           | Standard; rate = KL to this prior                                                                                       |
| Rate control            | **Capacity-controlled** objective: β · \|KL − C\| with C ∈ {2, 5, 10, 20, 50} nats, β = 10 (Burgess et al.)                                                                       | Sweeping C gives evenly spaced points on the curve; plain β sweeps cluster                                              |
| LLM                     | Qwen3-1.7B-Instruct, bf16, `enable_thinking=False`; frozen                                                                                                                        | Fits alongside TTS on one GPU; 0.6B variant for edge later                                                              |
| Soft prompts            | k = 8 vectors of dim d*model, produced by g*ψ MLP(z)                                                                                                                              | Prefix-tuning without touching weights                                                                                  |
| TTS                     | F5-TTS v1 Base (336M DiT, CFM)                                                                                                                                                    | Open, well-documented training code; distillation precedents (EPSS, IntMeanFlow)                                        |
| z → TTS injection       | c_ω(z) → vector of dim = time-embedding dim, **added to the timestep embedding** that drives AdaLN-zero in every DiT block; LoRA r=16 on DiT attention + MLP                      | Simplest path that reaches every block; F5 already routes global conditioning this way                                  |
| Speaker identity in TTS | via a **neutral-style reference prompt from the same speaker** (F5 infilling); style via z only                                                                                   | Disentangles _who_ (reference) from _how_ (z) — makes the speaker-leak control meaningful                               |
| Distillation            | Step 1: EPSS non-uniform 7-step (training-free). Step 2: **integral-velocity distillation** (IntMeanFlow-style): teacher ODE integral regressed by a student average-velocity net | Avoids JVP instability of from-scratch MeanFlow; teacher exists                                                         |
| Emotion judge           | emotion2vec+ large (9 classes) via FunASR; plus a **speech-only** linear probe trained on WavLM features of the held-out set                                                      | Public judge + one judge you control                                                                                    |
| Prosody metrics         | F0 via `pyworld` (harvest) and `torchcrepe` cross-check; energy via RMS; DTW-aligned Pearson r                                                                                    | Standard, cheap                                                                                                         |
| Speaker SIM             | `microsoft/wavlm-base-plus-sv` x-vectors (cosine)                                                                                                                                 | Off the shelf via `transformers`                                                                                        |
| Naturalness             | UTMOS22-strong (`torch.hub tarepan/SpeechMOS`)                                                                                                                                    | Standard                                                                                                                |
| Serving                 | FastRTC (Gradio WebRTC) for demo; vLLM for LLM streaming                                                                                                                          | Fastest route to a browser demo                                                                                         |

---

## 2. Data plan

| Corpus                                                              | Role                                                           | Fields needed                                     | Notes                                                                                                                           |
| ------------------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **Expresso** (HF `ylacombe/expresso`)                               | Stage-1 core: 4 speakers × 26 styles incl. `default` (neutral) | wav, text, speaker, style                         | The `default` style per speaker becomes the neutral reference prompt. Use read-speech subset first; conversational subset later |
| **ESD** (request; EN half: 10 speakers × 5 emotions, parallel text) | Stage-1 + **conflict set**                                     | wav, text, speaker, emotion                       | Parallel text across emotions = perfect lexical/acoustic conflict set                                                           |
| **RAVDESS**, **CREMA-D**                                            | Stage-1 augmentation, emotion-judge probe training             | wav, emotion, intensity                           | Acted; short; use for judge probe and robustness, not as the main curve                                                         |
| **MSP-Podcast** (apply day 1)                                       | Held-out naturalistic eval if it arrives                       | wav, emotion, arousal/valence                     | Optional                                                                                                                        |
| **Stage-2 synthetic dialogues**                                     | LLM training                                                   | (user_text, user_style) → reply_text, reply_style | Generated in week 4 (see §5)                                                                                                    |

**Manifest format** (`data/manifests/*.jsonl`):

```json
{
  "id": "expresso_ex01_happy_0001",
  "wav": "data/raw/expresso/…wav",
  "text": "…",
  "speaker": "ex01",
  "style": "happy",
  "lang": "en",
  "split": "train",
  "dur": 3.71
}
```

Splits: by _utterance_ within speaker for Stage 1 (we want z to generalise across texts, not speakers yet); hold out one Expresso speaker entirely for a speaker-generalisation check.

**Precompute (scripts/precompute\_\*.py)** — run once per corpus, fp16, saved under `data/cache/<feature>/<id>.npy`:

1. Whisper transcript (verify against ground-truth text; log WER of the transcript itself).
2. Whisper encoder states, WavLM layer-12 states (50 Hz).
3. Mel (100 × T at 93.75 fps).
4. Judge scores on **ground-truth audio**: emotion2vec logits, UTMOS, F0/energy contours, x-vector. These become the "ceiling" row in every table.

---

## 3. Milestone 1 — Baseline cascade + evaluation harness (Weeks 1–2, tag `w01-cascade`, `w02-harness`)

**Goal.** A working streaming cascade, a latency harness, an evaluation harness that produces the full metrics table on any set of (input wav, output wav, target text) triples, and all data cached.

**Exit criteria.**

- `python -m bhaavsetu.serve.fastrtc_app` → talk in browser, hear reply; per-stage latency printed.
- `python -m bhaavsetu.eval.run --pred <dir> --manifest test.jsonl` → CSV with WER, UTMOS, SIM, emotion acc, F0 r, energy r.
- Table 0: metrics of the **text cascade** and of **ground-truth audio** on the Expresso/ESD test split.
- All caches built; `EXPERIMENTS.md` has its first entries.

**Tasks (ordered).**

1. Environment: Python 3.11, torch 2.4+ cu12, `faster-whisper`, `transformers`, `vllm`, `f5-tts` (pip package + repo for training code), `funasr` (emotion2vec), `pyworld`, `torchcrepe`, `fastrtc`, `wandb`. Pin in `requirements.txt`. Verify F5-TTS inference and `f5-tts_train`-style fine-tuning run on a toy set before anything else.
2. Download scripts + manifest builders for Expresso, RAVDESS, CREMA-D; ESD/MSP-Podcast request emails sent.
3. Precompute pipeline (§2) with resumability and a `--limit` flag.
4. Evaluation harness (`bhaavsetu/eval/`):
   - `wer.py`: normalise text (Whisper normaliser), jiwer.
   - `utmos.py`: batch UTMOS.
   - `sim.py`: x-vector cosine between (a) output and _target speaker reference_ (should be high) and (b) output and _user audio_ (leak check; should be low/flat).
   - `emotion.py`: emotion2vec label + probabilities; accuracy vs. input style label (map Expresso's 26 styles → coarse 6–8 classes; keep fine-grained for the style probe).
   - `prosody.py`: F0 (voiced frames only), energy; DTW on log-F0 z-scored per speaker; Pearson r and RMSE.
   - `rate.py`: reads KL per utterance from model outputs; reports mean/std, active dims (KL_i > 0.01).
   - `run.py`: orchestrates, writes CSV + a markdown table.
5. Cascade (`serve/cascade.py`): faster-whisper (VAD-gated, `vad_filter=True`) → Qwen3-1.7B via vLLM streaming (system prompt: concise spoken-assistant persona) → F5-TTS sentence-chunked streaming (generate per clause, play back progressively) → Vocos.
6. Latency harness (`eval/latency.py`): feed pre-recorded user turns via a loopback WebRTC client; timestamp _client-side_: end-of-speech → first ASR final, → first LLM token, → first audio chunk, → playback start. Report P50/P95 over ≥100 turns. Add `tc netem` profile scripts for later.
7. Tests: `tests/kl_sanity.py` (analytic KL matches MC), `tests/toy_2d_flow.py` (CFM on 2-D Gaussian mixture recovers modes with Euler 32 steps — reuse for distillation sanity in M4).

**Pitfalls.**

- F5-TTS expects the reference prompt text + generated text concatenated; keep utilities for building `(ref_wav, ref_text, gen_text)` triples per speaker.
- Whisper VAD end-pointing silence is the biggest latency term; parametrise it (300/500/800 ms) and report it explicitly so later "we made it faster" claims are honest.
- emotion2vec class set ≠ your style set; write the mapping once in `configs/data/style_map.yaml`.

**Week-1/2 report content.** Problem framing; metric definitions; Table 0 (cascade vs. ground truth); latency breakdown bar chart; data statistics; risks.

---

## 4. Milestone 2 — Paralinguistic channel + Stage-1 reconstruction + first curve (Week 3, tag `w03-rd-curve`)

**Goal.** Train q*φ and c*ω so that F5-TTS, given neutral reference (speaker) + text + z, reproduces the _style_ of the original utterance; sweep capacity C; plot the first rate–distortion curve.

**Exit criteria (go/no-go).**

- Curve over C ∈ {2, 5, 10, 20, 50} nats with ≥3 seeds at two points.
- **Go** if emotion accuracy and F0 r increase monotonically with C and the C=20 point beats the cascade (R=0) by a margin larger than seed variance, at WER within +0.5 abs.
- **No-go** → diagnose (§4.4); if still flat after one week, pivot per the fallback plan.

### 4.1 Model: `models/para_encoder.py`

```
h: [B, T, 1024] (WavLM L12, fp16 cached), mask: [B, T]
AttentiveStatsPooling(h) -> [B, 2048]        # attention weights over frames, mean+std
MLP: 2048 -> 512 -> (mu: d, logvar: d), GELU, LayerNorm
z = mu + exp(0.5*logvar) * eps
KL = 0.5 * sum(exp(logvar) + mu^2 - 1 - logvar, dim=-1)   # per utterance, nats
```

Optional text input: concatenate a frozen sentence embedding of t (e.g., Qwen3 mean-pooled last hidden) to the pooled vector so q*φ can \_subtract* lexical content — start without it; add as an ablation.

### 4.2 TTS conditioning: `models/tts_cond.py`

- Load F5-TTS v1 Base; wrap the DiT so the timestep embedding `t_emb` becomes `t_emb + c_ω(z)` where `c_ω` = MLP(d → 256 → t_emb_dim) with **zero-initialised last layer** (so at init the model is exactly the pretrained F5).
- Add LoRA (r=16, α=32) to attention q/k/v/o and MLP in all DiT blocks; keep ConvNeXt text encoder frozen.
- Classifier-free guidance: during training drop z (replace with a learned null vector) with p=0.2 so we can use CFG on z at inference (`guidance_z ∈ {1, 2, 3}`). Also keep F5's own text/ref dropout.

### 4.3 Stage-1 training: `train/stage1_recon.py`

- Batch: for each utterance u (speaker s, style σ): ref = a `default`-style clip of speaker s (random, 3–6 s), text_ref, text_u, mel_u, h_u.
- Forward: z ~ q*φ(h_u); loss_cfm = F5 infilling CFM loss on mel_u conditioned on (ref, text, t_emb + c*ω(z)).
- Total loss = loss_cfm + β · |KL − C| (β = 10; linear warm-up of C from 0 over first 2k steps). Log KL, active dims, loss_cfm.
- Optimiser: AdamW, lr 1e-4 for q*φ/c*ω, 5e-5 for LoRA; bf16; grad-clip 1.0; EMA 0.999 on trainable params.
- Steps: 15–25k at batch ≈ 64 utterances (or F5's frame-budget batching ~ 38k frames). Estimate 6–10 H100-hours per capacity point → the 5-point sweep ≈ 40–50 H100-hours; seeds add ~20.
- Checkpoint every 2k steps; evaluate every 5k on a 300-utterance dev set (fast eval: emotion acc, F0 r, WER on 100 items).

### 4.4 Evaluation & figure

- Test protocol: for each test utterance, generate with (neutral ref of same speaker, text, z from **the test utterance's own audio**). Metrics from §3 harness. Also generate with **z = 0** (prior mean) as the "no-style" control — should collapse to neutral.
- `scripts/make_figures.py` → Figure 1: x = mean KL (nats), y = emotion acc / F0 r / style-probe acc; horizontal lines for cascade and ground truth; error bars over seeds.
- Speaker-leak panel: SIM(output, user) vs. C. Should stay flat.

### 4.5 If the curve is flat (diagnosis order)

1. Check KL is actually near C (controller working) and active dims > 0.
2. Check c*ω gradients are non-zero and LoRA is training; try injecting c*ω(z) via a _separate_ AdaLN rather than adding to t_emb.
3. Check the task is learnable: give the TTS the _actual_ reference audio of the styled clip (style transfer upper bound). If that also fails to change emotion acc, the judge or the TTS is the problem, not z.
4. Increase λ on the CFM loss vs. KL (i.e., lower β) or raise C to 100 to see if _any_ rate helps.
5. Swap features: Whisper encoder instead of WavLM.

**Week-3 report content.** Model derivation (ELBO → rate–distortion form; why capacity control), Figure 1 (teacher), speaker-leak panel, go/no-go statement, EXPERIMENTS.md excerpt with failed configs.

---

## 5. Milestone 3 — LLM soft-prompt injection + conflict set (Weeks 4–5, tag `w04-stage2-data`, `w05-llm`)

**Goal.** Show the frozen LLM's _reply content_ responds to z; build and evaluate on the conflict set.

**Exit criteria.**

- Stage-2 dataset (~20–40k turns) with quality spot-check.
- Reply-change rate and LLM-judge appropriateness on the conflict set: soft-prompt model > text-only cascade > (ideally) ≥ discrete-tag baseline at matched rate.
- WER/UTMOS of end-to-end audio unchanged vs. Stage 1.

### 5.1 Stage-2 data generation (`scripts/gen_stage2.py`)

Source user turns:

- **Real audio:** Expresso (styled read + conversational lines), ESD sentences (5 emotions, parallel), CREMA-D sentences.
- **Conflict set (held out, never trained on):** ESD parallel sentences whose text is emotionally neutral (filter with a text-emotion classifier: neutral prob > 0.8), each available in 5 acoustic emotions; plus 50 hand-written sarcasm items rendered by two TTS engines in "sarcastic/flat" vs. "sincere" delivery (verify with the emotion judge and a quick human pass).

Reply generation (use a strong open LLM via vLLM, e.g., Qwen3-32B, or an API — data only, no restricted audio involved):

- Prompt: `User said: "<text>". Delivery: <style label> (intensity <x>). Write the assistant's spoken reply (≤ 2 sentences) that responds appropriately to BOTH the words and the delivery. Then output a one-word target delivery style for the reply from {warm, calm, upbeat, apologetic, matter-of-fact, gentle}.` → `reply_text`, `reply_style`.
- Also generate a **text-only reply** (no delivery info) per item for contrastive analysis and to seed the discrete-tag baseline's expected behaviour.
- Reply audio targets for c*ω training: render `reply_text` in `reply_style` with F5-TTS + a fixed agent voice + **style reference clips** from Expresso mapped to the 6 reply styles (or reuse Stage-1 z's of Expresso clips of that style — cleaner: pick a random Expresso clip of the target style, encode with q*φ, use its z as the target-side conditioning).

### 5.2 Soft-prompt injection: `models/soft_prompt.py`

```
g_psi: MLP d -> 512 -> k*d_model  (k=8), output reshaped [B, k, d_model], LayerNorm, zero-init last layer
inputs_embeds = concat(embed(system+chat prefix tokens), g_psi(z), embed(user text + assistant header))
labels: -100 everywhere except assistant reply tokens
```

- Qwen3 chat template with `enable_thinking=False`. Insert the soft prompts _inside the user message_ (after "User (delivery cues):" marker) rather than at position 0, so the prefix sits next to the text it modifies; ablate position 0 in week 5 if time.
- Frozen LLM (bf16); trainable: g*ψ (+ q*φ optionally). Optional LoRA r=8 as ablation.

### 5.3 Stage-2 training: `train/stage2_llm.py`

- Phase A (2–3k steps): freeze q*φ (from best Stage-1 C=20 checkpoint); train g*ψ only on CE. lr 1e-4, batch 32, seq len ≤ 384. ~3–5 H100-hours.
- Phase B (joint, 5–10k steps): unfreeze q*φ and c*ω; loss = CE + λ·CFM (reply audio target) + β·|KL − C|. Two C points (10, 20) to see if content needs more rate than delivery. ~20–30 H100-hours.
- Guard against collapse: monitor active dims and Stage-1 delivery metrics during Phase B.

### 5.4 Evaluation

- **Reply-change rate**: fraction of conflict items where the reply differs meaningfully across acoustic emotions for the _same text_ (embedding distance threshold + LLM-judge "did the assistant respond to how the user felt?").
- **Appropriateness**: LLM judge given (text, true delivery, reply) → 1–5; report mean and agreement with a 100-item human check.
- **Baselines**: text cascade; cascade + `[user sounds <label>]` tag from emotion2vec (the ~2.6-bit channel); soft-prompt at C=10, 20.
- Sanity: replies for _neutral_ delivery should not degrade (no over-emotionalising) — measure judge score on neutral items.

**Week-4/5 report content.** Data recipe and examples; injection design; reply-change and appropriateness table; qualitative pairs (same text, two deliveries, two replies); any collapse issues.

---

## 6. Milestone 4 — Few-step decoder + re-measured curve (Weeks 5–6, tag `w06-distill`, `w06-rd-distilled`)

**Goal.** A 1–2-step decoder with the z-conditioning intact; re-run the Stage-1 curve; per-style degradation analysis.

**Exit criteria.**

- EPSS-7 and 1–2-NFE decoders evaluated on the same test set; Figure 1 gains a second (and third) curve; Figure 2 = per-style Δ(emotion acc) sorted by style frequency.
- Real-time factor and first-chunk latency of each decoder logged.

### 6.1 Training-free baseline (day 1)

- Implement EPSS non-uniform step schedule for F5's Euler sampler (dense steps near t=0, sparse later; 7 steps). Evaluate teacher-32, EPSS-7, uniform-7.

### 6.2 Integral-velocity distillation: `train/stage3_distill.py`

Student u*θ(x_t, r, t | cond) predicts the **average velocity** from time r to t; conditioning includes z via the same c*ω path (copy teacher weights; add a second time embedding for r).

```
sample x1 = mel (data), x0 ~ N(0,I); pick (r, t) with r < t (mix: 50% r=0,t=1 for 1-step; rest random)
x_t = (1-t) x0 + t x1  (F5's linear path; verify sign convention in repo)
# teacher integral: run teacher ODE from t to r with 8–16 Euler steps under the same cond (+CFG on text & z)
target = (x_r_teacher - x_t) / (r - t)            # average velocity over [r, t]
loss = || u_theta(x_t, r, t, cond) - target ||^2   (mask padded frames)
```

- Teacher is the Stage-1 fine-tuned F5 (with LoRA merged) at a fixed C (20) — one curve point first, then the full sweep only for the final student if budget allows (else evaluate the C=20 student and the C=5 student).
- Cost: teacher integrals dominate; cache nothing (x0 random) but use 8 Euler steps and batch 32 → ~15–25 H100-hours per student.
- Inference: 1-NFE: x1 = x0 + u_θ(x0, 1, 0)·1 ; 2-NFE: split at t=0.5.

Fallback: if the student diverges, run **consistency fine-tuning** from the EPSS schedule (train student to match teacher one EPSS step ahead) and report 4-NFE.

### 6.3 Analysis

- Re-run §4.4 evaluation with the distilled decoder(s).
- Figure 2: per-style Δ = acc_teacher − acc_student, with style training frequency on x; also Δ F0 r. This is the "does distillation collapse minority styles" result — write it up either way.
- Log RTF and first-chunk latency on a fixed 8-second sentence, batch 1, bf16, `torch.compile` on/off.

**Week-6 report content.** Distillation objective written as approximating the teacher's conditional flow; stability notes; Figures 1–2; latency table for decoders.

---

## 7. Weeks 7–8 — Integration, human study, write-up (tags `w07-demo`, `w08-final`)

**Week 7.**

- Wire q*φ → g*ψ → LLM → c_ω → D_1 into `serve/pipeline.py`; FastRTC app with a **capacity slider** (choose checkpoint C), a "text-only / tag / BhaavSetu" toggle, and a decoder toggle (teacher / EPSS / 1-NFE). Show live KL of the current utterance.
- Stretch: off-the-shelf latent lip-sync (MuseTalk 1.5) fed by the output audio in a side panel. Engineering only; document as Phase-2 hook.
- Latency P50/P95 with `tc netem` 0/50/100 ms RTT on the LLM hop (to foreshadow the fast/slow split).
- Launch the listening test (15 listeners, ~60 items): emotion-match (pick the delivery), A/B preference vs. cascade, MOS. Use a simple web form; randomise; include attention checks.

**Week 8.**

- Ablations to include: WavLM vs. Whisper features; d ∈ {4, 16, 32}; frozen vs. LoRA LLM; soft-prompt position; with/without text input to q_φ.
- Final report structure: 1 Problem & product → 2 Model (channel ELBO/rate–distortion, soft-prompt likelihood view, CFM decoder, distillation as conditional-flow approximation) → 3 Experimental setup → 4 Results (Fig 1, Fig 2, Table 1, human study) → 5 Analysis (leakage, collapse, failure cases) → 6 System & latency (one page + appendix) → 7 Limitations & Phase 2.
- Demo video (2–3 min): the sarcasm example, the slider, the decoder toggle with the latency meter.

---

## 8. Compute & schedule summary

| Milestone                              | Wall-clock | H100-hours (est.) | Parallelisable?                     |
| -------------------------------------- | ---------- | ----------------- | ----------------------------------- |
| M1 caches + baseline                   | W1–2       | 10–20             | precompute on GPU 2 while coding    |
| M2 Stage-1 sweep (5 C × ~8 h) + seeds  | W3         | 50–70             | 2 runs at a time on 2 GPUs          |
| M3 Stage-2 data + training             | W4–5       | 30–45             | data gen on GPU 2                   |
| M4 distillation (2 students) + re-eval | W5–6       | 40–60             | students in parallel                |
| Ablations + demo + eval                | W7–8       | 30–50             | —                                   |
| **Total**                              |            | **~160–245**      | leaves margin under the 300–400 cap |

---

## 9. Phase 2 hooks to build in now (zero extra cost)

- Manifests carry `lang`; all text normalisers are keyed by `lang`.
- ASR is behind an interface (`features/asr.py: transcribe(wav, lang)`) so IndicWhisper / AI4Bharat IndicConformer can replace faster-whisper. (Note: _IndicVoices_ is the dataset; the ASR models are IndicConformer / IndicWav2Vec / IndicWhisper.)
- TTS is behind `serve/tts.py: synth(text, cond)` so IndicF5 can drop in; keep c_ω's interface as "vector added to t_emb".
- The LLM hop in `serve/pipeline.py` is an async client with an injectable RTT — the deferral head later just chooses between two clients.
- Avatar receives `(audio_chunk, z)` even if it ignores z today.

---

## 10. First five working days (29 Sep – 3 Oct)

| Day     | Do                                                                                                                                                       |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tue 29  | Repo skeleton; env; verify F5-TTS inference + a 200-step fine-tune on 20 clips runs; send ESD + MSP-Podcast requests; `LICENSES.md`                      |
| Wed 30  | Expresso/RAVDESS/CREMA-D download + manifests; precompute transcripts, WavLM/Whisper features, mels (launch overnight)                                   |
| Thu 1   | Eval harness: WER, UTMOS, SIM, emotion2vec, F0/energy; run on ground-truth test audio → first numbers                                                    |
| Fri 2   | Cascade in FastRTC; latency harness v0; **Table 0**; tag `w01-cascade`; write `reports/w01.md`                                                           |
| Sat/Mon | Start `para_encoder.py`, `tts_cond.py`; `tests/overfit_one_batch.py` on 8 clips (Stage 1 should reproduce style on the training clips within ~500 steps) |

---

## 11. Known pitfalls checklist

- [ ] F5-TTS linear-path sign convention (x_t = (1−t)x0 + t·x1 vs. reverse) — read the sampler before writing the distillation target.
- [ ] Zero-init the last layers of c*ω and g*ψ; otherwise the pretrained models are destroyed on step 1.
- [ ] KL in nats per utterance, summed over dims — don't average over dims or you will misreport rate by a factor of d.
- [ ] Capacity controller: clamp C schedule, and log |KL − C|; if the model "buys" rate it doesn't use, active-dims will be < d.
- [ ] emotion2vec runs at 16 kHz — resample outputs before judging; keep judge inputs identical in length/normalisation for all systems.
- [ ] Speaker-leak metric must use the _user's_ audio vs. output; the usual SIM (output vs. agent reference) is a different number.
- [ ] Qwen3 thinking mode off; strip any `<think>` tokens from replies before TTS.
- [ ] vLLM and F5 on the same GPU: cap vLLM `gpu_memory_utilization` ≈ 0.35.
- [ ] Never commit audio or restricted data; `.gitignore data/raw data/cache`.
- [ ] Every negative result goes into `EXPERIMENTS.md` the same day.
