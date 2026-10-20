# BhaavSetu — Week 1 Guide (29 Sep – 3 Oct 2026)

---

## What "done" looks like on Friday

1. `git tag w01-cascade` exists.
2. You can open a browser, speak, and hear the assistant answer (text cascade: Whisper → Qwen3 → F5-TTS).
3. `python -m bhaavsetu.eval.run --pred runs/cascade_test --manifest data/manifests/expresso_read_test.jsonl` prints a table with WER, UTMOS, speaker-SIM, emotion accuracy, F0 correlation.
4. **Table 0** exists: two rows — _ground-truth audio_ and _text cascade_ — on the same test split. This is the R = 0 point of your rate–distortion curve.
5. Features are cached for Expresso-read (and RAVDESS/CREMA-D if time), and you know the size on disk.
6. `reports/w01.md` is written: 1–2 pages, mostly tables and a latency bar chart.

If on Thursday night item 3 isn't working, drop item 2's polish (the browser UI) and finish the harness. The harness is the research instrument; the UI is a demo.

---

## Part A — Data: what to download, which part, and in what shape

### A.1 Start with exactly one corpus: Expresso, `read` config

**Why this one first.** Four professional speakers, studio quality, every speaker recorded in every style, transcripts included, and — critically — a `default` (neutral) style per speaker. That neutral style is what you'll use as the _speaker reference prompt_ for F5-TTS from Week 3 onward, so that identity comes from the reference and style comes from z. No other public corpus gives you that structure this cleanly.

**Source.** Hugging Face `ylacombe/expresso`, config `read`, split `train` (the only split). It contains 11,615 examples with fields `audio`, `text`, `speaker_id`, `style`, `id` (e.g. `ex01_confused_00001`). Audio is 48 kHz mono. License CC BY-NC 4.0 — research use, which is our situation; put one line in `LICENSES.md`.

**Which part to use.**

- Speakers: all four (`ex01`–`ex04`). Two male, two female.
- Styles: the eight read styles — `default`, `confused`, `enunciated`, `happy`, `laughing`, `sad`, `whisper`, `sympathetic`. **Drop the singing styles** (the config lists 11 style values; anything singing-related is out — it will wreck WER and F0 statistics).
- Duration filter: keep 1.0 s ≤ dur ≤ 15.0 s. F5-TTS training is happiest under ~20 s; the eval judges are unreliable under 1 s.
- Text filter: drop utterances whose transcript is empty or contains only punctuation. Keep the text as given; normalisation happens at WER time, not in the manifest.

Expect roughly 10k usable utterances, ~10 hours.

**Splits (do this once, save the assignment, never change it).**

- `ex04` → **speaker-holdout** set (all styles). Not used for training in any stage. Tells you whether z generalises to an unseen voice.
- `ex01`–`ex03` → split _by utterance id_ within each (speaker, style) cell: 90 % train / 5 % dev / 5 % test. Stratifying by cell guarantees every style of every speaker appears in every split.
- Fix the seed (`seed=1337`) and write `data/manifests/expresso_read_{train,dev,test,spk_holdout}.jsonl`.

### A.2 Second and third corpora (Thursday/Friday if time; otherwise Week 2)

| Corpus                    | Why                                                                                                       | Size                                        | What to keep                                                                                                                                                                                                                                                                                                                                                                                   | Access                                         |
| ------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| **RAVDESS** (speech only) | Categorical emotions with intensity; good for training your own emotion probe and for cross-corpus checks | 24 actors, 1,440 speech files, 48 kHz       | All 1,440 speech files; ignore song files. Emotions coded in the filename: `03-01-EE-II-SS-RR-AA.wav` → third field EE: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised; fourth field II intensity (01 normal, 02 strong). Only two sentences ("Kids are talking by the door", "Dogs are sitting by the door") — so **not** for WER, fine for emotion/F0 | Zenodo, CC BY-NC-SA 4.0, direct download       |
| **CREMA-D**               | More speakers (91), six emotions, 12 sentences; the largest free acted set                                | 7,442 clips, audio at 16 kHz in `AudioWAV/` | All clips. Filename `1001_DFA_ANG_XX.wav` → actor, sentence code, emotion (ANG, DIS, FEA, HAP, NEU, SAD), intensity (LO, MD, HI, XX)                                                                                                                                                                                                                                                           | GitHub, Open Database License, direct download |
| **ESD** (English half)    | Parallel text across 5 emotions — your **conflict set** for Week 4                                        | 10 EN speakers × 5 emotions × 350 sentences | Request now; don't block on it                                                                                                                                                                                                                                                                                                                                                                 | Google-form request to the authors             |
| **MSP-Podcast**           | Naturalistic held-out eval                                                                                | large                                       | Request now; academic license by request                                                                                                                                                                                                                                                                                                                                                       | Optional                                       |

**Send the ESD and MSP-Podcast requests on Tuesday.** They take days to weeks.

### A.3 File formats and on-disk layout (decide once)

Store three audio versions, because three consumers need three sample rates:

```
data/raw/<corpus>/…                      # untouched originals (48 kHz Expresso, etc.)
data/audio24k/<corpus>/<id>.wav          # 24 kHz mono, 16-bit PCM  → F5-TTS / Vocos path (mel target, reference prompts)
data/audio16k/<corpus>/<id>.wav          # 16 kHz mono, 16-bit PCM  → Whisper, WavLM, emotion2vec, UTMOS, x-vector
```

Resample with `torchaudio.functional.resample` (or `sox`/`ffmpeg` with `-ar` and a high-quality resampler); peak-normalise to −1 dBFS; **do not** loudness-normalise per utterance (energy is a feature you want to keep).

Manifests are JSON Lines, one utterance per line:

```json
{
  "id": "ex01_happy_00012",
  "corpus": "expresso",
  "wav24": "data/audio24k/expresso/ex01_happy_00012.wav",
  "wav16": "data/audio16k/expresso/ex01_happy_00012.wav",
  "text": "Nothing like a good laugh!",
  "speaker": "ex01",
  "style": "happy",
  "emotion_coarse": "happy",
  "lang": "en",
  "split": "train",
  "dur": 1.94
}
```

`style` is the corpus's own label; `emotion_coarse` is your mapped label (see A.4). Keep both.

Feature caches (Wednesday's overnight job), one file per utterance, `float16`, saved with `numpy.save` or `safetensors`:

```
data/cache/mel24/<id>.npy         # [100, T_mel]   T_mel = frames at hop 256 @ 24 kHz (93.75 fps)
data/cache/wavlm_l12/<id>.npy     # [T_50hz, 1024] WavLM-large hidden states, layer 12, 16 kHz input
data/cache/whisper_enc/<id>.npy   # [T_50hz, 1280] Whisper-large-v3 encoder last layer, trimmed to true length
data/cache/asr/<id>.json          # {"text_asr": "...", "segments":[...], "wer_vs_ref": 0.0}
data/cache/judge_gt/<id>.json     # {"emo_logits":[9], "utmos":3.9, "f0":[...], "energy":[...], "xvec":[512]}
```

Rule of thumb for disk: Expresso-read ≈ 10 h → WavLM cache ≈ 10 h × 3600 × 50 × 1024 × 2 bytes ≈ 3.7 GB; Whisper encoder ≈ 4.6 GB; mel ≈ 0.7 GB. Fine on local SSD.

**Important trimming detail for Whisper encoder states.** Whisper pads every input to 30 s (1,500 encoder frames). Save only the first `ceil(dur × 50)` frames, or your attentive pooling in Week 3 will average over 25 seconds of padding embeddings.

### A.4 Label mapping (write `configs/data/style_map.yaml` on Wednesday)

emotion2vec+ outputs nine classes: `angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown`. Map corpus labels onto a **coarse** set you can evaluate with it, and keep the fine-grained style for your own probe:

| Corpus label                                  | emotion_coarse                                   | Notes                                                                                                                                         |
| --------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Expresso `default`, `enunciated`              | neutral                                          |                                                                                                                                               |
| Expresso `happy`, `laughing`                  | happy                                            |                                                                                                                                               |
| Expresso `sad`                                | sad                                              |                                                                                                                                               |
| Expresso `confused`, `sympathetic`, `whisper` | other                                            | emotion2vec has no class for these — this is exactly why you also train a **style probe** (Week 2/3) on WavLM features with the 8 fine labels |
| RAVDESS 01/02                                 | neutral                                          | treat `calm` as neutral                                                                                                                       |
| RAVDESS 03–08                                 | happy, sad, angry, fearful, disgusted, surprised |                                                                                                                                               |
| CREMA-D NEU/HAP/SAD/ANG/FEA/DIS               | neutral, happy, sad, angry, fearful, disgusted   |                                                                                                                                               |

Report **both** numbers from Week 3 on: emotion2vec coarse accuracy (public judge, comparable across papers) and fine-style probe accuracy (your judge, sensitive to whisper/confused/sympathetic).

---

## Part B — Models: what to load, and their specifications

All are open-weight and load from Hugging Face or pip. Put every row into `LICENSES.md`.

### B.1 Frozen components you will _use_ (not train) this week

| Role                              | Model                                                                                | Key specs                                                                                                                                             | Input                        | VRAM (bf16/int8)                                                        | Notes                                                                                                                                                                               |
| --------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **ASR**                           | `faster-whisper` **large-v3** (CTranslate2), `compute_type="int8_float16"`           | 1.55 B params; 128-mel front end; 30 s windows; multilingual incl. Hindi                                                                              | 16 kHz                       | ~3–4 GB                                                                 | Use `vad_filter=True`, `beam_size=1` for latency; `word_timestamps=False` for now. Also gives you the encoder if you use the `transformers` Whisper for feature caching (see below) |
| **Acoustic features (primary)**   | `microsoft/wavlm-large`                                                              | 24 transformer layers, hidden 1024, ~317 M params; CNN front end at 20 ms → 50 Hz frames                                                              | 16 kHz                       | ~1.5 GB                                                                 | Take `hidden_states[12]` (0 = CNN output, so this is the 12th transformer layer). Mid layers carry prosody/emotion best. Cache once                                                 |
| **Acoustic features (secondary)** | `openai/whisper-large-v3` via `transformers`, encoder only                           | 32 encoder layers, d = 1280; 1,500 frames per 30 s (50 Hz)                                                                                            | 16 kHz                       | ~3 GB                                                                   | Cache last encoder layer, trimmed to true length. You'll ablate WavLM vs Whisper in Week 3                                                                                          |
| **LLM**                           | `Qwen/Qwen3-1.7B` (instruct-capable; use chat template with `enable_thinking=False`) | ~1.7 B params, 28 layers, hidden 2048, 32k context                                                                                                    | text                         | ~4 GB weights; vLLM with `gpu_memory_utilization≈0.35` on an 80 GB card | Serve with vLLM (`vllm serve Qwen/Qwen3-1.7B --enable-prefix-caching`), stream tokens. Strip any `<think>…</think>` if it appears                                                   |
| **TTS**                           | **F5-TTS v1 Base** (`SWivid/F5-TTS`, `F5TTS_v1_Base`)                                | ~336 M DiT; conditional flow matching in mel space; **24 kHz, 100 mel bins, hop 256, n_fft/win 1024**; Euler sampler, default 32 steps, Sway sampling | text + reference (wav, text) | ~3 GB                                                                   | Zero-shot voice via a 3–10 s reference clip. Pick **one agent voice** now (e.g. an `ex02_default_*` clip of 5–8 s with clean text) and freeze it as `configs/agent_voice.yaml`      |
| **Vocoder**                       | **Vocos** (`charactr/vocos-mel-24khz`, shipped with F5)                              | mel-100 @ 24 kHz → waveform                                                                                                                           | mel                          | small                                                                   | Comes with F5-TTS; nothing to do                                                                                                                                                    |

### B.2 Frozen _judges_ (the evaluation harness)

| Metric                 | Model                                                                          | Specs                                                                                         | Input                                | Output          | Notes                                                                                                                                                             |
| ---------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------- | ------------------------------------ | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| WER                    | `faster-whisper large-v3` (same as ASR) + `jiwer`                              | —                                                                                             | 16 kHz                               | float           | Normalise both hypothesis and reference with the Whisper English normaliser before scoring. Report WER on _generated_ audio vs. the text you asked the TTS to say |
| Naturalness            | **UTMOS22-strong** via `torch.hub.load("tarepan/SpeechMOS", "utmos22_strong")` | MOS predictor trained on VoiceMOS 2022                                                        | **16 kHz**, mono, float32 in [−1, 1] | MOS 1–5         | Batch it; it's fast                                                                                                                                               |
| Speaker similarity     | `microsoft/wavlm-base-plus-sv` (`WavLMForXVector`)                             | 512-d x-vector                                                                                | 16 kHz                               | cosine          | Two numbers every time: SIM(output, agent reference) — should be high; SIM(output, **user** input) — the leak check, should be low and flat                       |
| Emotion                | **emotion2vec+ large** via FunASR (`iic/emotion2vec_plus_large`)               | 9 classes (angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown), ~300 M | 16 kHz                               | logits + label  | Use `granularity="utterance"`. Save the full logit vector, not just argmax                                                                                        |
| F0                     | `pyworld` (`harvest` → `stonemask`), cross-check with `torchcrepe` on a sample | frame period 10 ms                                                                            | 16 kHz                               | contour         | Voiced frames only; log-F0; z-score per _speaker_ before correlating so pitch range differences don't masquerade as style                                         |
| Energy                 | RMS over 25 ms windows, 10 ms hop                                              | —                                                                                             | 16 kHz                               | contour         | dB scale                                                                                                                                                          |
| Alignment for contours | DTW (`fastdtw` or `dtaidistance`) between generated and reference contours     | —                                                                                             | —                                    | Pearson r, RMSE | Also report _un-aligned_ global statistics (mean F0, F0 std, speaking rate) — cheaper and often just as diagnostic                                                |

### B.3 Nothing trainable this week

Resist the urge to start `para_encoder.py` before Thursday. If you finish early, the _right_ extra task is `tests/toy_2d_flow.py`: a 2-D conditional flow-matching model on a Gaussian mixture with an Euler sampler. You will reuse it in Week 6 to sanity-check the distillation target, and writing it teaches you F5's path convention (x_t = (1−t)·x₀ + t·x₁ — verify in the repo) before you touch the real model.

---

## Part C — The week, day by day

### Tuesday 29 Sep — Environment, F5 sanity, requests, skeleton

Morning

- Create the repo from the skeleton in `PLAN.md`. Commit `PLAN.md`, `EXPERIMENTS.md` (empty table header), `LICENSES.md`, `.gitignore` (exclude `data/raw`, `data/audio*`, `data/cache`, `runs/`).
- `conda`/`uv` env, Python 3.11, CUDA 12.x torch. Pin versions in `requirements.txt` as you install.
- Install `f5-tts` (pip) **and** clone the repo (you need its training code later). Run its CLI once with any 5-s clip: `f5-tts_infer-cli --model F5TTS_v1_Base --ref_audio … --ref_text … --gen_text "Hello from BhaavSetu."` Listen. This confirms CUDA, Vocos, and the mel config are all correct.

Afternoon

- Send the **ESD** and **MSP-Podcast** requests. Note the date in `EXPERIMENTS.md`.
- Install `faster-whisper`, `vllm`, `funasr` (emotion2vec), `pyworld`, `torchcrepe`, `jiwer`, `fastrtc`, `wandb`. Smoke-test each on one file. FunASR and vLLM are the two most likely to fight over dependencies — if they do, put vLLM in its own env and talk to it over HTTP (you'll do that in production anyway).
- Start `scripts/download_expresso.py` (use `datasets.load_dataset("ylacombe/expresso", "read")`, then write wavs out — don't train from parquet directly).

End of day: F5 speaks; three requests sent; repo pushed.

### Wednesday 30 Sep — Data in, manifests, overnight precompute

- Finish Expresso export: 48 k → `audio24k/`, `audio16k/`; duration/style filters; manifests with the split rule in A.1. Print per-(speaker, style) counts — you should see a near-balanced grid; if a cell is empty, your filter is wrong.
- Write `configs/data/style_map.yaml` (A.4).
- Write `scripts/precompute_features.py` with `--feature {mel24,wavlm_l12,whisper_enc,asr}` and `--limit`, resumable (skip if file exists). Test on 50 utterances; check shapes: mel `[100, T]`, WavLM `[T50, 1024]`, Whisper `[T50, 1280]` with `T50 ≈ dur×50`.
- Launch the full precompute overnight on one GPU. Expresso-read only.
- If time: RAVDESS + CREMA-D download and manifest builders (filename parsing in A.2). Don't precompute them yet.

Common mistake today: mixing sample rates. Put an `assert sr == 16000` / `24000` at the top of every feature function.

### Thursday 1 Oct — The evaluation harness, and Table 0's first row

- Implement `bhaavsetu/eval/{wer,utmos,sim,emotion,prosody}.py`, each exposing `score(pred_wav16, ref) -> dict`. Then `eval/run.py`: takes a manifest and a directory of predicted wavs named `<id>.wav`, writes `metrics.csv` (one row per utterance) and `summary.md` (means ± std, per-style breakdown).
- Run it with **ground-truth audio as the prediction** on `expresso_read_test.jsonl`. This gives the ceiling row: WER should be low (Whisper vs. Expresso transcripts, typically a few percent), UTMOS ~3.5–4.5, SIM(output, agent ref) whatever it is for the _true_ speaker, emotion accuracy against `emotion_coarse` — write down whatever it is; it will be far from 100 % for `other`, and that's a finding, not a bug.
- Also run it on `spk_holdout` to see if any metric is speaker-sensitive.
- Cache these judge outputs to `data/cache/judge_gt/`.

Write, in `EXPERIMENTS.md`, one paragraph: "What do the judges agree/disagree on for ground truth?" You'll cite this paragraph in Week 3 when someone asks whether the judge or the model is at fault.

### Friday 2 Oct — Cascade, latency, Table 0, report, tag

- `serve/cascade.py`: `transcribe(wav16) -> text` (faster-whisper) → `reply(text) -> stream of tokens` (vLLM HTTP, system prompt: "You are a concise spoken assistant. Reply in at most two sentences.") → `synth(text_chunk, agent_voice) -> wav24` (F5, 32 steps; split on sentence punctuation and synthesise per sentence so first audio is early) → Vocos.
- `serve/fastrtc_app.py`: wrap in FastRTC's `ReplyOnPause`-style handler. Get it working locally; a browser tab and a headset are enough.
- `eval/latency.py`: feed 50 pre-recorded test utterances; log timestamps at (a) user speech end, (b) ASR final, (c) first LLM token, (d) first TTS chunk ready, (e) first audio played. P50/P95 for each gap. Record the VAD end-of-speech silence setting (e.g. 500 ms) explicitly in the table.
- **Table 0**: run the cascade _offline_ on the test split — for each test utterance, take the transcript, generate the reply text, synthesise it with the agent voice — and evaluate. Note: for the _reconstruction_ rows in Week 3 the target text equals the input text; for the cascade row this week you're simply establishing baseline WER/UTMOS/SIM of the agent voice and the emotion distribution of its output (expect ~all `neutral`). Put both rows (ground truth, cascade) in one markdown table.
- Tag `w01-cascade`. Write `reports/w01.md`.

### Weekend / Monday — Only if Friday's list is done

- `tests/toy_2d_flow.py` (B.3).
- Skim the F5-TTS DiT code and find, and write down in `EXPERIMENTS.md`: (1) where the timestep embedding is created, (2) how it reaches AdaLN in each block, (3) the sampler's path convention. These three facts are what Week 3's `tts_cond.py` depends on.

---

## Part D — The Week-1 report (`reports/w01.md`)

Aim for 1–2 pages. Suggested sections:

1. **What was built** — one paragraph + the repo tag.
2. **Data** — corpus, filters, split table (speaker × style × split counts), disk footprint.
3. **Evaluation protocol** — one line per metric: model, input SR, what it measures, known limitations (e.g., "emotion2vec has no class for whisper/confused; a fine-style probe will be added").
4. **Table 0** — ground truth vs. text cascade.
5. **Latency breakdown** — bar chart of the five gaps, P50/P95, VAD setting stated.
6. **Observations** — three bullets max: what the judges disagree on, anything surprising in the data, the biggest latency term.
7. **Next week** — precompute RAVDESS/CREMA-D; `para_encoder.py`, `tts_cond.py`; overfit-on-8-clips test; Stage-1 training loop.
8. **Risks** — ESD access, FunASR/vLLM dependency conflicts, anything red.

Your professor is grading a _research process_. A report that says "the emotion judge is only 61 % accurate on ground truth for the `other` class, so we will train a style probe" is worth more than a report with a prettier demo and no such sentence.

---

## Part E — Ten things that will go wrong (and the fix)

1. **Whisper returns "Thank you." on silence** → keep `vad_filter=True`; drop segments with `no_speech_prob > 0.6`.
2. **FunASR and vLLM dependency clash** → separate env for vLLM; HTTP client.
3. **UTMOS gives ~1.0 for everything** → wrong sample rate or int16 not scaled to float; it wants 16 kHz float32.
4. **emotion2vec crashes on short clips** → pad to ≥ 1 s with silence before judging; log which clips were padded.
5. **F5 output clipped or metallic** → reference clip too long (> 10 s) or reference text mismatched; keep 5–8 s, exact text.
6. **x-vector SIM is ~0.9 for everything** → you're comparing output with the _agent_ reference in both slots; the leak check must use the _user_ input clip.
7. **F0 correlation is noise** → you correlated raw Hz across speakers; use log-F0, voiced frames only, z-score per speaker, DTW-align.
8. **Manifests differ between runs** → the split was regenerated with a new seed; splits are written once and committed (the jsonl is small — commit it).
9. **Whisper features are 1,500 frames for a 2-s clip** → trim to `ceil(dur×50)`.
10. **Precompute dies at 3 a.m.** → make it resumable by file existence and run it under `nohup`/`tmux` with a log.

---

_One last supervisory note._ Keep a `questions.md` for anything you don't understand in the F5-TTS or Qwen code this week — path conventions, why AdaLN-zero is zero-initialised, what Sway sampling does. We'll go through it before Week 3, because those are exactly the questions that turn into report Section 2 (the model derivation).
