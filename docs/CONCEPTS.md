# BhaavSetu — How the Pieces Fit

This explains the *why, what and how* of each component. Decisions and numbers are in [NOTES.md](NOTES.md), and the schedule is in [PLAN.MD](PLAN.MD).

---

## 1. The problem in one picture

A normal voice assistant is a **text cascade**:

```
user audio ──► ASR (Whisper) ──► text ──► LLM (Qwen3) ──► reply text ──► TTS (F5) ──► reply audio
```

Everything after the ASR step sees only **words**. If the user says *"Great, just great."* sarcastically, the cascade can't tell that from a sincere version. The reply also comes back in one fixed, neutral delivery.

**BhaavSetu adds a second, very narrow channel next to the text.** It's a small vector **z** that carries *how* something was said:

```
                ┌──► ASR ──► text ───────────────┐
user audio ─────┤                                 ▼
                └──► WavLM ──► q_φ ──► z ──┬──► LLM (via soft prompts g_ψ) ──► reply text
                                           │                                     │
                                           └──► c_ω ──► F5-TTS ◄─────────────────┘
                                                          │
                                                          ▼
                                                   mel ──► Vocos ──► reply audio
```

- **q_φ** is the paralinguistic encoder, which you'll write in Week 3. It turns audio features into z.
- **g_ψ** turns z into a few "soft prompt" vectors for the LLM, so the *content* of the reply can react to delivery (Weeks 4–5).
- **c_ω** turns z into a conditioning vector for F5, so the *delivery* of the reply can vary (Week 3).

**The research question** is how many nats of information z needs to carry before style comes through. That's the rate–distortion curve:
- **Rate** is the KL of z from its prior, measured in nats. The plain text cascade is rate = 0, which is why it's the R = 0 point in Table 0.
- **Distortion** is how wrong the style comes out, measured by the emotion judge and the F0 correlation.

---

## 2. Components at a glance

| Component | What it is | Input → output | Trained? | Role |
|---|---|---|---|---|
| **faster-whisper large-v3** | ASR | 16 kHz wav → text | frozen | turns user speech into text; also the WER judge |
| **WavLM-large** | self-supervised speech encoder | 16 kHz wav → `[T, 1024]` at 50 Hz | frozen | what q_φ reads to build z (main option) |
| **Whisper encoder** | ASR model's encoder half | 16 kHz wav → `[T, 1280]` at 50 Hz | frozen | alternative input to q_φ (Week 3 comparison) |
| **q_φ** (`para_encoder.py`) | small attentive-pooling network | `[T, 1024]` → z (16 numbers) | **trained** | squeezes delivery into a few nats |
| **Qwen3-1.7B** | LLM | text (+ soft prompts) → reply text | frozen | decides what to say |
| **g_ψ** (`soft_prompt.py`) | MLP | z → 8 vectors fed to the LLM | **trained** | lets z influence the content of the reply |
| **F5-TTS v1** | flow-matching TTS that works on mels | text + reference mel → mel | frozen + LoRA | decides how it sounds |
| **c_ω** (`tts_cond.py`) | MLP | z → a vector added to F5's timestep embedding | **trained** | lets z influence the delivery |
| **Vocos** | vocoder | mel → 24 kHz wav | frozen | turns F5's mel into audio |

"Frozen" means we never update the model's weights. That's why we can run it **once** and cache its output, which is exactly what `precompute_features.py` does.

---

## 3. The caches: why each one exists

Rule from PLAN.MD §0: *training loops should only touch trainable parameters and cached tensors.* Every frozen model gets run on the data once, and training reads its outputs from disk. Training then never pays for running a 300 M-parameter model for every clip in every epoch.

### 3.1 `mel24`: the output side (what F5 must produce)

**What a mel is.**
- An STFT cuts audio into overlapping windows: 1024 samples per window, a new window every 256 samples. Each window gives the energy at each frequency.
- A mel spectrogram groups those frequencies into 100 bands spaced the way human hearing is (finer at low pitch, coarser at high), then takes the log.
- Result: a `[100, T]` image of the audio at 24000 / 256 = **93.75 frames per second**.
- Pitch shows up as harmonic stripes, loudness as brightness, and whisper as no harmonics plus noise.

**Why F5 uses it.** F5-TTS doesn't produce waveforms. It produces *this exact mel*, and Vocos turns the mel into a waveform. The mel is the format F5 works in, so our mels must match F5's settings exactly. Your copy-synthesis check confirmed they do.

**How it will be used (Week 3, Stage 1).** F5 is trained by *infilling*: it's given a mel with a section blanked out, plus the text, and learns to fill in the blank. For each training utterance:
- The **target** is the cached mel of the styled clip, e.g. `ex01_happy_00012`. In flow-matching terms this is x₁, the "clean data" end.
- The **reference prompt** is the cached mel of a *neutral* clip from the same speaker, e.g. `ex01_default_00007`. It tells F5 *who* is speaking.
- F5 starts from noise x₀ and learns the velocity that carries it to x₁, conditioned on the text, the reference and z.

The mel cache therefore supplies both ends of every Stage-1 example: the voice prompt and the target.

### 3.2 `wavlm_l12`: the input side (what q_φ reads to produce z)

**What WavLM is.** It's a speech model pre-trained on about 94k hours of audio with no labels. Parts of the audio are hidden and the model must predict what's missing, so it learns a general representation of speech.
- A CNN front end turns every 20 ms of audio into one frame (50 Hz).
- 24 transformer layers then refine those frames, so each frame becomes a 1024-number vector that takes the context around it into account.

**Why layer 12, not the last layer.**
- Early layers encode raw acoustics.
- The last layers specialise in predicting the hidden parts during pre-training, which is close to phonetic content.
- **Middle layers** are where prosody, emotion and speaker cues are strongest. That's what we want z to carry.

**Why not use the mel directly as input?** The mel has everything, mixed together: content, speaker, room, style. WavLM-L12 has already organised the audio into features where things like "sad" and "whispered" are easy to separate. That makes q_φ's job, and its training, much smaller.

**How it will be used (Week 3).** In `para_encoder.py`:
```
h = wavlm_l12 cache        [T, 1024]   (one vector per 20 ms)
AttentiveStatsPooling(h) → [2048]      (weighted mean + std over time: one vector per utterance)
MLP → μ, log σ²            [16], [16]
z = μ + σ·ε                [16]        (the sampled style code)
KL(q(z|h) ‖ N(0, I))       (the "rate" in nats)
```
WavLM gives one vector per 20 ms frame, but z is **one vector per utterance**. The pooling step learns which frames matter for style (the laugh, the sigh) and summarises them.

### 3.3 `whisper_enc`: an alternative input, for one comparison

- **Same role as WavLM:** `[T, 1280]` at 50 Hz, a possible input to q_φ.
- **Why have it at all:** Whisper was trained to transcribe, so its features lean toward content. But you already run Whisper for ASR, so in a deployed system they'd come at no extra cost.
- **Week 3 comparison:** train q_φ on WavLM, then on Whisper, and compare the curves. Caching both now makes that comparison cheap.
- **Trimming:** Whisper always pads input to 30 s, which is why you keep only the first ⌈N/320⌉ frames.

### 3.4 `asr`: transcripts and their accuracy

- Whisper's transcript of the **real** recordings, plus WER against the true text.
- This is the ASR ceiling: if Whisper already gets 3 % WER on real audio, a generated clip at 4 % is close to perfect.
- It also flags bad data, such as clips whose transcript doesn't match the audio.

---

## 4. Why the neutral reference + z split matters

F5 gets *two* sources of information about the output voice:
- the **reference mel** (a neutral clip of the speaker), which says *who* is speaking;
- **z** (from the styled clip), which says *how* they're speaking.

The reference is always neutral, so the only way F5 can produce "happy" is through z. That's what makes z measurable.

Two controls check this:
- **z = 0** (the prior mean) should give neutral output.
- **The speaker-leak check:** SIM(output, user audio) should stay flat as capacity grows. If it rises, z is carrying *who* instead of *how*.

---

## 5. The evaluation judges (frozen, read-only)

All judges take 16 kHz audio. That's why every clip is also stored as 16 kHz.

| Judge | Measures | Read it as |
|---|---|---|
| Whisper + jiwer → **WER** | did it say the right words | lower is better; style must not cost intelligibility |
| **UTMOS** | predicted naturalness (1–5) | ~4 for clean studio speech |
| **x-vector SIM** | speaker similarity (cosine) | output vs. agent reference should be high; output vs. user audio should stay low and flat (leak check) |
| **emotion2vec+** | emotion class (9) | coarse emotion accuracy; blind to whisper/confused, hence the style probe |
| **F0 / energy** | pitch and loudness contours | Pearson r after DTW alignment; this is "prosody transfer" |

**Ground-truth audio scored by these same judges is the ceiling row in every table.** If emotion2vec only gets 60 % on *real* happy clips, a model at 55 % is near the limit of what the judge can measure, not failing.

### 5.1 Where each judge is used in the project

The models are the hypothesis; the judges are the experiment. The central claim is: *a few nats of z carry how the user spoke, through a frozen LLM, into how the assistant replies, without carrying who they are.* Each part of that sentence has a judge attached.

| Role | Judge(s) | Where it appears |
|---|---|---|
| **y-axis of the rate–distortion curve** (Figure 1) | emotion2vec accuracy, F0 correlation, style-probe accuracy | Weeks 3, 5, 6: every curve (teacher vs. student, WavLM vs. Whisper, d sweep) is these numbers vs. KL in nats |
| **Speaker-leak control** | SIM(output, *user* audio) | Panel next to Figure 1; must stay flat as capacity C grows, or z is carrying identity, not style |
| **"Did we break the TTS?" guards** | WER, UTMOS | Any style gain that costs intelligibility or naturalness is not a gain; Week 4 requires these unchanged vs. Stage 1 |
| **Who-to-blame rule** | all, on ground truth | If style transfer with the *real* reference audio also fails to move emotion accuracy, the judge or the TTS is at fault, not z. Only possible because the ceiling row was measured in Week 1 |
| **Your own judge** | style probe (linear, on cached WavLM features, 8 fine labels) | emotion2vec is blind to whisper/confused/sympathetic; report public judge for comparability *and* the probe for sensitivity |
| **Conflict set** (Week 4) | emotion2vec on inputs, LLM judge on replies | Same neutral text spoken happy vs. sad: verify the inputs differ acoustically, then score whether the reply changed appropriately |

Judge outputs on frozen audio are cached once (`data/cache/judge_gt/`) and every run logs the same metric names to W&B, so all curves can be regenerated from the run table without re-running inference.

### 5.2 How the harness is built (`bhaavsetu/eval/`)

**Why one driver and five small judges.** Every table in the project (Table 0, the curve, the distillation comparison) is "the same judges on a different set of wavs". So the judges know nothing about *which* system produced the audio: each one is a module with

```
score(pred_wav16, ref) -> dict
```

and `run.py` is the only thing that knows where the wavs came from. Swapping the system means pointing `--pred` at another directory; adding a metric means adding a module and its name to `--judges`.

**What `pred_wav16` and `ref` are.**
- `pred_wav16`: the audio being judged, always 1-D float32 at 16 kHz in [−1, 1]. `run.py` loads it with `load_wav16`, which resamples anything (24 kHz F5 output, 48 kHz raw) with soxr and refuses int16-scaled data. No loudness or peak normalisation happens here, so every system is judged on identical terms and energy stays a feature.
- `ref`: everything a judge might need to compare against: the manifest row (text, speaker, style, `emotion_coarse`), the ground-truth / user audio of the same utterance (`gt_wav16`), the cached ground-truth judge outputs if they exist (`gt`, from `data/cache/judge_gt/<id>.json`), the frozen agent voice (`agent`, from `configs/agent_voice.yaml`), and a flag `pred_is_gt`.

Which part of `ref` each judge uses is the point of the judge:

| judge | compares the prediction with | why |
|---|---|---|
| `wer` | `row["text"]` | did it say the right words |
| `utmos` | nothing | naturalness is a property of the clip alone |
| `sim` | `agent["wav16"]` **and** `gt_wav16` | voice should match the agent (high) and *not* the user (leak check) |
| `emotion` | `row["emotion_coarse"]` | coarse emotion accuracy of the public judge |
| `prosody` | contours of `gt_wav16` | how much of the pitch/energy movement came through |

**Scalars vs arrays.** A judge returns one flat dict. Scalars (`wer`, `utmos`, `sim_agent`, `emo_pred`, `f0_r`, …) become columns of `metrics.csv` and are averaged in `summary.md`. Lists and arrays (`xvec` [512], `emo_probs` [9], `f0`, `energy_db`) are kept only in the per-utterance JSON. That JSON is the Week-1 `judge_gt` cache when `--pred gt`, and later runs read it through `ref["gt"]`, so the user side of SIM and the reference contours for prosody are computed once, ever.

**Why the ground-truth run comes first.** With `--pred gt` the prediction *is* the user audio, so `sim_user = 1` and `f0_r = 1` by construction; those numbers are not interesting. What the run produces is (1) the ceiling values of WER, UTMOS and emotion accuracy that every later row is read against, and (2) the cache above. It also tells us what the judges *can't* see on real audio, e.g. emotion accuracy on `other` (whisper, confused), which is the sentence the Week-1 report must contain.

**Resumability.** Each utterance's JSON records which judges have run. Re-running only computes judges that are missing, so the judges can be implemented and run one at a time (`--judges wer`, then `--judges wer utmos`, …) and a crash at utterance 300 costs nothing. `--overwrite` recomputes everything; a judge exception is logged to `errors.log` and leaves a blank cell rather than killing the run.

---

## 6. Glossary

- **Sample rate:** samples per second. We use 24 kHz for F5/Vocos (their training rate) and 16 kHz for every analysis model (their training rate).
- **Hop / frame rate:** how far the analysis window moves each step. A hop of 256 at 24 kHz gives 93.75 fps (mel). A stride of 320 at 16 kHz gives 50 fps (WavLM/Whisper).
- **Copy-synthesis:** mel → vocoder → audio, without any TTS model. It's the best quality F5 can reach, because F5 can never beat its vocoder.
- **Flow matching (CFM):** learn a velocity field that moves noise x₀ to data x₁ along x_t = (1−t)x₀ + t·x₁. Sampling integrates it in a few Euler steps (32 by default).
- **AdaLN:** each DiT block scales and shifts its activations using a vector computed from the timestep embedding. Adding c_ω(z) to that embedding reaches every block.
- **Zero-init:** the last layer of c_ω / g_ψ starts at 0, so at step 0 the model is exactly the pretrained one. Training can only add style; it can't wreck the model on step 1.
- **KL / nats:** the information z carries beyond the prior, summed over z's dimensions. 1 nat ≈ 1.44 bits. "C = 10 nats" means z may carry about 14 bits of delivery.
- **Soft prompt:** vectors placed into the LLM's input sequence in place of word embeddings. The LLM reads them like words it has never seen.
