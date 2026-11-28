# BhaavSetu: Final Course Project Report

**Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents**

**Gaurav** · Deep Generative Models Course Project

Related files: [Project history](PROJECT_HISTORY.md) · [Revised Scope (v2)](PROBLEM_STATEMENT_v2.md) · [Media Showcase & Demo Turns](../submission/SHOWCASE.md) · [Experiment Log](EXPERIMENTS.MD)

---

## Abstract

Standard modular voice agents follow an ASR → LLM → TTS → avatar cascade. Because speech is converted to text after the first step, paralinguistic information about *how* something was said is discarded before response generation, TTS synthesis, or facial animation. End-to-end speech language models retain raw acoustic features, but tie all components to a single model family and training corpus.

In this project, we study an intermediate design: keeping all large foundation models frozen and swappable while adding a narrow, capacity-controlled continuous latent `z` learned by a β-VAE (`q_φ`) over frozen WavLM features. The same latent `z` is passed to three downstream consumers: (1) frozen Llama-3.1-8B-Instruct via `k = 8` learned soft prompts (`g_ψ(z)`), (2) a latent conditional flow-matching talking-face DiT via a zero-initialized adaLN branch (`c_ω(z)`) with classifier-free guidance and 1-step reflow distillation, and (3) a rule-based TTS and 3D avatar policy.

Evaluated on unseen CREMA-D test speakers across four research questions:
- **RQ1 (Rate–distortion and speaker leakage):** Around 0.5 nats of `z` already matches a 74-dimensional hand-crafted prosody vector for linear emotion decoding (0.459–0.481 vs. 0.463, chance 0.171), rising to 0.560 at `C = 16` nats. Conditioning the VAE decoder on a neutral reference clip from the same speaker keeps most speaker identity out of `z`; removing that reference triples the same-speaker cosine similarity gap (0.068 → 0.235 at `C = 4`, 0.107 → 0.239 at `C = 16`).
- **RQ2 (Present vs. used paralinguistics):** Linear probes on Ultravox v0.6 recover emotion from its LLM-space audio tokens at 0.539 accuracy, yet its replies on the conflict set remain at chance recoverability (0.160 vs. 0.167 for text-only). Soft prompts `g_ψ(z)` into the same frozen Llama weights raise distinct-reply rate from 0.17 to 0.60–0.66 and judged appropriateness from 3.64 to 4.04 ± 0.03 (3 seeds at `C = 4`), though much of this shift reflects generic sympathy rather than fine-grained emotion separation (recoverability 0.199 vs. 0.333 for the privileged teacher).
- **RQ3 (Per-consumer information budget):** Using a judge-free likelihood lower bound `Î(reply; delivery | text)`, the LLM turns 0.135–0.271 nats of `z` into reply variation (rising to 0.460 nats with emotion prototypes), compared with 1.485 nats for the text-prompted teacher. In contrast, the flow-matching face model uses effectively 0 nats of `z`, because its driving audio input already contains the acoustic delivery (`I(z; face | audio) ≈ 0`).
- **RQ4 (Real-time distillation):** Online reflow compresses 4-step guided face sampling (12 passes, 24.3 ms per 320 ms window) to a single pass at 2.1 ms (11.5× faster), maintaining emotion accuracy (0.513 vs. 0.460) and lowering latent MSE to ground truth (0.592 vs. 0.722).

---

## 1. Motivation and Final Scope

Spoken language conveys both lexical content (*what* was said) and paralinguistic delivery (tone, emotion, emphasis, and prosody). When a modular voice pipeline passes only an ASR transcript `t` to the LLM, utterances like *"Another meeting got added for tomorrow"* receive the same response whether spoken cheerfully or sarcastically. Conversely, monolithic speech-to-speech models keep audio features inside the backbone, making it costly to swap an ASR or TTS for new domains or Indian languages, and—as our experiments show—they still tend to ignore delivery when trained primarily on content.

The goal of BhaavSetu is to keep large pretrained components frozen and modular while introducing a compact, rate-controlled channel `z` alongside `t` whose bandwidth can be measured in nats.

The original proposal described a broader Indian, multilingual agent. The final implementation studies the latent interface on acted English CREMA-D speech, with a talking-face flow-matching decoder as the generative visual consumer. The [project history](PROJECT_HISTORY.md) records the dataset, backbone, decoder, and demo-policy changes; the commit history provides the detailed timeline.

---

## 2. Method

```mermaid
flowchart LR
    mic([user speech]) --> asr[Whisper ASR]
    mic --> wavlm[WavLM-base+<br/>frozen]
    asr -->|transcript t| llm
    wavlm -->|h| qphi["q_φ β-VAE<br/>capacity C nats"]
    qphi -->|z_user| gpsi["g_ψ: z → 8 soft prompts"]
    gpsi --> llm["Llama-3.1-8B-Instruct<br/>frozen"]
    llm -->|reply| tts[Kokoro TTS]
    qphi -->|emotion probabilities| pol[affect policy]
    pol -->|z_agent| tts
    pol -->|z_agent| th[TalkingHead 3-D mood]
    pol -->|z_agent| face["flow-matching face<br/>CFM-DiT + c_ω(z)"]
    tts -->|agent audio| face
    classDef learned fill:#dbeafe,stroke:#257de0,color:#191919
    class qphi,gpsi,face learned
```

*Figure 1. BhaavSetu pipeline. Shaded modules (`q_φ`, `g_ψ`, and Stage 3 face conditioning `c_ω` + DiT fine-tune) are trained; Whisper, WavLM-base-plus, Llama-3.1-8B-Instruct, Kokoro TTS, and the face VAE remain frozen. For the end-to-end comparison, raw audio goes directly to Ultravox on the same Llama weights.*

### 2.1 Dataset and Conflict-Set Evaluation Split

CREMA-D (Cao et al., 2014) comprises 7,442 clips from 91 actors speaking 12 neutral sentences across six emotions (*angry, disgust, fear, happy, neutral, sad*). We partition speakers into 73 training (5,966 clips), 9 validation (738 clips), and 9 unseen test actors (738 clips) with seed 1337 (`scripts/cremad_manifest.py`). Three CREMA-D sentences (TIE, IWW, ITH; 162 test-speaker clips) are held out from Stage 2 LLM training as **Set A**, and 20 held-out ambiguous prompts (e.g., *"Another meeting got added"*) paired with test-speaker `z` latents form **Set B** (120 items), giving a 282-item conflict set.

### 2.2 Stage 1: Capacity-Controlled Paralinguistic β-VAE (`q_φ`)

The encoder (`bhaavsetu/models/para_encoder.py`, 0.37 M parameters) takes a learned softmax mix of frozen WavLM-base-plus layers `{3, 6, 9, 12}` at 50 Hz and applies attentive statistics pooling to output a `d = 16` Gaussian posterior `q_φ(z | h) = N(μ, diag σ²)`.

The decoder `p_θ(x | z, s, t)` reconstructs a standardized target `x` combining a 74-d F0/energy vector (10 summary statistics and 32-point pitch/energy contours) with the 768-d pooled WavLM layer-9 mean (weighted by 74/768 so both modalities contribute equally). Conditioning the decoder on a leave-one-out speaker reference `s` (mean `x` of the same speaker's neutral clips) and sentence embedding `t` gives the decoder *who* is speaking and *what* is said, forcing `z` to encode only delivery deviations.

Following Burgess et al. (2018), training pins the rate in nats to a capacity target `C ∈ {0.5, 1, 2, 4, 8, 16, 32}` (annealed over the first 30% of 4,000 steps):

```
L_1 = E_{q_φ}[ -log p_θ(x | z, s, t) ] + β · | KL(q_φ(z | h) || N(0, I)) - C |,   β = 50.
```

We compare the unsupervised β-VAE (`unsup`), a VIB variant adding `λ · CE(e | z)` (`λ = 1`) via a linear emotion head (`vib`), an ablation without speaker reference (`nos`), and an ablation adding a gradient-reversal speaker classifier on top of `s` (`adv`, Ganin & Lempitsky, 2015).

### 2.3 Stage 2: Soft-Prompt Bridge into a Frozen LLM (`g_ψ`)

In `bhaavsetu/models/soft_prompt.py`, each user turn is formatted as `[Delivery cues: <p_1>...<p_8>] <transcript>`, replacing the eight placeholder embeddings with:

```
g_ψ(z) = P_0 + MLP(z) ∈ R^{8 × 4096},
```

where `P_0` is initialized from a descriptive text anchor and the final layer of the `16 → 512 → 8×4096` MLP is zero-initialized (17.1 M parameters) so step 0 reproduces plain-text behavior (`tests/test_soft_prompt.py`).

To train `g_ψ` without modifying Llama-3.1-8B-Instruct, we generate synthetic replies from the same frozen Llama acting as a privileged teacher told the emotion label in brackets (89 training prompts × 6 emotions × 3 samples = 1,602 training replies; plus 276 held-out replies across 23 prompts). During training (`bhaavsetu/train/stage2_softprompt.py`), `g_ψ` minimizes next-token cross-entropy (`ℓ_content`) on the teacher reply while receiving `z ~ q_φ(z | h)` from a random training clip of that emotion.

Because pure cross-entropy can be lowered by imitating the teacher's average sympathetic style regardless of `z`, we also test a contrastive InfoNCE variant (`--contrast 2`, `λ = 0.1`) scoring each reply against `N = 2` mismatched-emotion `z` vectors, alongside a matched batch-size-5 plain-CE control (`1,200` steps).

### 2.4 Stage 3: `z`-Conditioned Flow-Matching Face and Reflow Distillation

In `bhaavsetu/face/cfm_z.py`, we extend the 14.3 M-parameter latent rectified-flow DiT from `third_party/flowavatar/` (predicting 8-frame windows of `4 × 8 × 8` mouth-crop latents from WavLM audio `a` and speaker token `id`) with a zero-initialized two-layer MLP `c_ω(z)` (`16 → 384 → 384`) added to the per-frame adaLN conditioning trunk (`tests/test_face_z.py`). Training minimizes the rectified-flow velocity loss on CREMA-D face shards (6,707 train / 728 val clips):

```
ℓ_style = E_{t, x_0, x_1} || v_θ(x_t, t | a, id, z) - (x_1 - x_0) ||^2,   x_t = (1 - t) x_0 + t x_1.
```

Dropping `z` with `p = 0.1` to a learned null embedding enables independent classifier-free guidance on audio (`s_a`) and `z` (`s_z`):

```
v = v_∅ + s_a (v_{a,∅z} - v_∅) + s_z (v_{a,z} - v_{a,∅z}).
```

We also train a `no-z` control with `z` always dropped. To eliminate the 12-pass overhead of 4-step guided Euler sampling, online reflow distillation (`bhaavsetu/train/stage3_reflow.py`) trains a student initialized from the `C = 4` teacher on straight paths `x̂_1 - x_0` generated by the 4-step guided teacher (`s_a = 2, s_z = 1.5`), baking guidance into a single forward pass.

### 2.5 Baselines, Voice Policy, and Evaluation Metrics

For TTS and 3D avatar output (`demo/affect.py`), inferred user emotion maps via an *empathic* or *mirror* policy to a target agent emotion and its prototype `z_agent`, driving FlowAvatar directly, TalkingHead mood, and Kokoro speaking rate / style-vector blends (`configs/agent_voice.yaml`).

We evaluate LLM responses against four baselines sharing the same Llama-3.1-8B weights: `text_only` (rate 0), `tag_pred` (predicted emotion from `q_φ`'s VIB head appended as text, `≤ 1.79` nats), `tag_oracle` (true emotion label, teacher upper bound), and `ultravox` (Ultravox v0.6 receiving raw audio). Responses on the 282 conflict items are scored by Qwen2.5-7B-Instruct for **recoverability** (6-way emotion classification from reply text alone) and **appropriateness** (1–5 given the true delivery), plus **distinct-reply rate** across the six deliveries per prompt.

To avoid relying solely on an LLM judge, we also compute a judge-free InfoNCE mutual information lower bound `Î(reply; delivery | text)` on the 276 held-out teacher replies:

```
Î = E_{x, e} [ log p(y_e | x, c_e) - log ( (1/6) Σ_{e'} p(y_e | x, c_{e'}) ) ],
```

where `c_{e'} = g_ψ(z_{e'})` is marginalized over 4 unseen test clips per emotion `e'` (or evaluated with the emotion prototype). `Î` is bounded above by `log 6 ≈ 1.79` nats and equals 0 for `text_only`.

### 2.6 Training Summary

All runs trained on a single 48 GB NVIDIA A6000 (`export_results.py` and `make_showcase.py` export tables/plots from `runs/`):

| Stage | Trainable params | Data | Steps × batch | LR | Time (1× A6000) |
|---|---|---|---:|---:|---:|
| 1. `q_φ` + decoder | 0.37 M enc (1.55 M total) | 73 train actors, cached WavLM | 4,000 × 64 | 1e-3 | ~1 min / run |
| 2. `g_ψ` soft prompt | 17.1 M | 1,602 teacher replies + clip `z` | 600 × 16 | 3e-4 | ~19 min |
| 3. Face `c_ω` + DiT | 14.3 M (EMA) | CREMA-D mouth latents | 8,000 × 64 | 5e-5 (`c_ω`: 5e-4) | ~68 min |
| RQ4 reflow student | 14.3 M | Online 4-step teacher paths | 2,000 × 64 | 2e-5 | ~98 min |

![Training curves](../submission/media/figures/training_curves.png)

*Figure 2. Training curves (seed 0): Stage 1 KL tracks each capacity target `C`; Stage 2 reply cross-entropy is nearly identical across `C ∈ {1, 4, 16}`; Stage 3 velocity loss is virtually unchanged between `z` and `no-z`; Stage 4 reflow steadily reduces path regression MSE.*

---

## 3. Experimental Results

All audio and LLM numbers below are measured on the 9 unseen CREMA-D test actors; full CSV/JSON/Markdown tables are committed in [reports/results/](../reports/results/).

### 3.1 RQ1: Rate–Distortion and Speaker Leakage

![R-D curves](../submission/media/figures/rd_curve.png)

*Figure 3. Unseen-speaker emotion probe, speaker-ID leakage probe, and prosody MSE across `C ∈ [0.5, 32]` nats (error bars: ±1 std across 3 seeds at `C = 2, 8`).*

| Representation | Rate (nats) | Emotion probe ↑ | Speaker-ID ↓ |
|---|---:|---:|---:|
| Text only (chance) | 0.00 | 0.171 | 0.111 |
| `z`, β-VAE (`C = 0.5`) | 0.51 | 0.459 | 0.366 |
| `z`, β-VAE + VIB (`C = 0.5`) | 0.51 | 0.481 | 0.301 |
| `z`, VIB (`C = 4`) | 4.00 | 0.484 | 0.417 |
| `z`, VIB (`C = 16`) | 16.00 | 0.560 | 0.361 |
| `z`, VIB (`C = 32`) | 32.01 | 0.561 | 0.449 |
| 74-d prosody vector | — | 0.463 | 0.389 |
| Raw WavLM-L9 (768-d) | ∞ | 0.630 | 0.810 |
| Ultravox audio tower (1280-d) | ∞ | 0.648 | — |
| Ultravox LLM-space audio tokens (4096-d) | ∞ | 0.539 | — |

At 0.51 nats (`1–2` active dimensions), linear emotion probe accuracy on `μ_φ` already reaches 0.459–0.481, matching the 74-d prosody baseline (0.463) and climbing to 0.560–0.561 at `C ≥ 16` nats (raw WavLM-L9: 0.630). Across 3 seeds at `C = 2` and `C = 8`, seed variance is ±0.014–0.020 on emotion accuracy and ±0.016–0.062 on speaker ID.

![z space by emotion](../submission/media/figures/zspace_emotion.png)

*Figure 4. PCA of `C = 16` VIB latents across 738 unseen-speaker test clips: anger and sadness lie at opposite poles of the dominant arousal axis while disgust, fear, and happiness overlap centrally.*

![Speaker leakage cosine](../submission/media/figures/zspace_speaker.png)

*Figure 5. Cosine similarity for pairs of test clips with **different** emotions (`C = 16`). With speaker reference `s` (left), sharing a speaker raises similarity by 0.11; without `s` (right), the gap rises to 0.24.*

**Speaker-leakage ablations** ([rd_table.md](../reports/results/rd_table.md)):

| Variant | `C` | Emotion probe ↑ | Speaker-ID ↓ | Emo cos-gap ↑ | Spk cos-gap ↓ | Prosody MSE |
|---|---:|---:|---:|---:|---:|---:|
| β-VAE with speaker ref `s` | 4 / 16 | 0.484 / 0.539 | 0.375 / 0.356 | 0.41 / 0.36 | **0.068 / 0.107** | 0.514 / 0.477 |
| `no-s` (no speaker ref) | 4 / 16 | 0.492 / 0.519 | 0.426 / 0.523 | 0.29 / 0.21 | **0.235 / 0.239** | 0.429 / 0.332 |
| `+ adv` (GRL adversary) | 4 / 16 | 0.474 / 0.538 | 0.384 / 0.394 | 0.41 / 0.36 | 0.071 / 0.110 | 0.518 / 0.475 |

Removing `s` lowers reconstruction MSE (0.514 → 0.429 at `C=4`, 0.477 → 0.332 at `C=16`) because encoding speaker traits helps reconstruct `x`, causing the same-speaker cosine gap to triple (0.068 → 0.235 at `C=4`). Adding a gradient-reversal speaker adversary on top of `s` leaves all metrics within seed noise. Note that speaker-ID accuracy (0.28–0.45) remains above the 0.111 chance floor, so `s` reduces rather than eliminates identity leakage.

### 3.2 RQ2: Present vs. Used Paralinguistics in End-to-End and Modular LLMs

Linear probing on Ultravox v0.6 ([ultravox_probe.json](../reports/results/ultravox_probe.json)) achieves 0.648 emotion accuracy at the audio-tower output and **0.539** on the 4096-d projected tokens fed directly into Llama-3.1-8B. Thus, emotion is strongly encoded in Ultravox's LLM input.

![Present vs used](../submission/media/figures/present_vs_used.png)

*Figure 6. Emotion decodable from each LLM's input versus emotion recoverable from its replies.*

![Conflict metrics](../submission/media/figures/conflict_metrics.png)

*Figure 7. Conflict-set metrics across baselines and BhaavSetu capacities (282 items; Qwen2.5-7B judge).*

| System | Rate (nats) | Recoverability ↑ | Appropriateness ↑ (1–5) | Approp. (neutral) | Distinct replies ↑ |
|---|---:|---:|---:|---:|---:|
| `text_only` | 0 | 0.167 | 3.64 | 4.70 | 0.17 |
| `ultravox` (Set A, 162 items) | ∞ | **0.160** | **3.62** | 4.70 | 0.48 |
| `tag_pred` (`q_φ` head → text) | ≤ 1.79 | 0.216 | 4.18 | 3.57 | 0.61 |
| `bhaavsetu@C1` | 1 | 0.174 | 4.01 | 3.85 | 0.64 |
| `bhaavsetu@C4` (3 seeds) | 4 | 0.199 ± 0.013 | 4.04 ± 0.03 | 3.83 ± 0.32 | 0.60 ± 0.01 |
| `bhaavsetu@C16` | 16 | 0.177 | 4.13 | 3.81 | 0.66 |
| `bhaavsetu@C4_nce` (bs 5) | 4 | 0.191 | 4.05 | 4.19 | 0.54 |
| `tag_oracle` (teacher) | — | 0.333 | 4.61 | 4.21 | 0.96 |

On the conflict set ([conflict_table.md](../reports/results/conflict_table.md)), Ultravox's recoverability (0.160) and appropriateness (3.62) match `text_only` (0.167 and 3.64): despite minor ASR phrasing differences (distinct rate 0.48), its replies do not adapt to user affect.

Injecting `z` via `g_ψ` raises distinct replies to 0.60–0.66 and appropriateness to 4.01–4.13, approaching `tag_pred` (4.18). However, inspecting individual replies ([showcase_examples.md](../reports/results/showcase_examples.md)) shows a generic-empathy bias: neutral-item appropriateness drops from 4.70 to 3.49–3.85, and recoverability reaches only 0.174–0.206 (oracle: 0.333). With noisy per-clip `z`, cross-entropy training shifts every input toward the teacher's average sympathetic phrasing. Adding InfoNCE (`0.191` recov., `0.54` distinct) does not overcome this.

### 3.3 RQ3: Per-Consumer Information Budget

![RQ3 budget](../submission/media/figures/rq3_budget.png)

*Figure 8. Judge-free mutual information bound `Î(reply; delivery | text)` on 276 held-out replies against capacity `C`.*

| Conditioning | `Î(reply; delivery \| text)` (nats) ↑ | 6-way acc | `Î` (prototype `z`) |
|---|---:|---:|---:|
| `text_only` | 0.000 | 0.167 | — |
| `g_ψ`, `C = 1` | 0.135 ± 0.036 | 0.351 | 0.161 ± 0.036 |
| `g_ψ`, `C = 4` (3 seeds) | 0.167 ± 0.004 (seed std) | 0.326–0.344 | 0.117–0.197 |
| `g_ψ`, `C = 16` | 0.271 ± 0.050 | 0.428 | **0.460 ± 0.046** |
| `g_ψ`, `C = 4`, bs 5 CE control | 0.116 ± 0.039 | 0.304 | 0.160 ± 0.050 |
| `g_ψ`, `C = 4`, bs 5 + InfoNCE | 0.079 ± 0.030 | 0.275 | 0.100 ± 0.032 |
| `tag_oracle` (teacher) | 1.485 ± 0.029 | 0.888 | — |

**LLM consumer.** The likelihood bound `Î` ([llm_ce_summary.json](../reports/results/llm_ce_summary.json)) grows with `C` (0.135 → 0.167 → 0.271 nats), while `g_ψ` reduces matched reply NLL by 9.7–10.5 nats overall relative to step 0. Most of what `g_ψ` learns (~10 nats) is delivery-independent teacher style, and 0.14–0.27 nats capture delivery contrast. Evaluating with noise-free emotion prototypes nearly doubles `Î` at `C = 16` (0.460 nats, 0.525 accuracy), pointing to per-clip `q_φ` variance on unseen speakers as the primary bottleneck. The apparent drop under InfoNCE (0.079) is mostly explained by reducing batch size from 16 to 5 (control: 0.116), while the InfoNCE loss stays near chance (`log 3 ≈ 1.10`).

**Face consumer (150 validation clips, 4 guided steps).** Measuring both native emotion accuracy and `follow-z` (how often swapping `z` to another emotion prototype shifts the predicted face emotion away from the driving audio; [face_summary.csv](../reports/results/face_summary.csv)):

| Model | `s_z` | Emotion acc ↑ | Follow-z ↑ | Latent MSE ↓ |
|---|---:|---:|---:|---:|
| `flowavatar_base` (no CREMA-D fine-tune) | 1.0 | 0.487 | 0.100 | 0.736 |
| `face_noz` control (`z` always dropped) | 1.0 | 0.473 | 0.113 | 0.729 |
| `face_vib_C4` | 0.0 / 1.0 / 2.0 / 3.0 | 0.473 / 0.487 / 0.460 / 0.473 | 0.107 / 0.113 / 0.140 / 0.147 | 0.722–0.734 |
| `face_vib_C16` | 0.0 / 1.0 / 2.0 / 3.0 | 0.447 / 0.480 / 0.500 / 0.493 | 0.107 / 0.120 / 0.133 / 0.193 | 0.726–0.737 |

![Face z strip](../submission/media/figures/face_z_strip.png)

*Figure 9. Swapping `z_agent` across all six emotion prototypes with fixed TTS audio and noise seed changes `64 × 64` mouth pixels by at most 2.7 / 255 on average.*

The face model draws essentially zero nats from `z`: emotion accuracy (0.46–0.50) and `follow-z` (0.11–0.15, with 0.193 at `C = 16, s_z = 3` within ~2σ of `n = 150` plus classifier noise) stay close to `face_noz` (0.473 / 0.113). Even though `c_ω` moves away from zero initialization and `z` slightly lowers velocity loss (0.4525 vs. 0.4542), `z` is computed from the exact same audio already provided to the DiT via WavLM features, leaving `I(z; face | audio) ≈ 0`.

### 3.4 RQ4: Few-Step Flow-Matching Face Distillation

Benchmarking 150 validation clips (latent emotion classifier ceiling 0.804 on 728 ground-truth clips) with CUDA-synchronized timing on an A6000:

| Sampler | Passes / window | Emotion acc ↑ | Latent MSE ↓ | Latency (ms / 320 ms window) ↓ |
|---|---:|---:|---:|---:|
| Guided teacher (`C = 4`, 4 steps, CFG `s_a=2, s_z=2`) | 12 | 0.460 | 0.722 | 24.3 |
| Guided teacher (2 steps) | 6 | 0.473 | 0.702 | 12.2 |
| Guided teacher (1 step) | 3 | 0.533 | 0.955 | 6.2 |
| **Reflow student (1 step)** | **1** | **0.513** | **0.592** | **2.1** |
| Reflow student (2 steps) | 2 | 0.493 | 0.611 | 4.1 |
| Reflow student (4 steps) | 4 | 0.480 | 0.644 | 8.2 |

![RQ4 speed vs fidelity](../submission/media/figures/rq4_speed_fidelity.png)

*Figure 10. Inference time per 8-frame window vs. latent MSE to ground truth.*

![Face samplers](../submission/media/figures/face_samplers.png)

*Figure 11. Angry validation clip sampled with the 4-step teacher, naive 1-step teacher (washed out, MSE 0.955), and 1-step reflow student (sharp lip motion at 2.1 ms).*

Online reflow delivers an 11.5× speedup over the 4-step guided teacher (2.1 ms vs. 24.3 ms), preserves emotion accuracy (0.513 vs. 0.460), and improves latent MSE (0.592 vs. 0.722), whereas cutting the un-distilled teacher to 1 step degrades output quality (MSE 0.955). One caveat is that L2 regression toward deterministic teacher endpoints can slightly smooth fine motion, and no perceptual video metric such as FVD was computed.

### 3.5 Voice Policy and Live Demo

Testing Kokoro's rule-based prosody policy across 12 CREMA-D sentences × 6 targets ([voice_policy_table.md](../reports/results/voice_policy_table.md)) confirms shifts in duration and F0 (`sad`: 1.57 → 1.84 s, median F0 211 → 182 Hz; `happy`: 1.57 → 1.43 s; `angry`: F0 spread 2.93 → 3.44 st). However, feeding synthesized Kokoro audio back into `q_φ` gives chance read-back accuracy (0.167 off vs. 0.170 on) because `q_φ` predicts *angry* for nearly all synthetic clips due to domain shift from acted human speech.

![Voice policy](../submission/media/figures/voice_policy.png)

*Figure 12. Duration and median F0 changes under the Kokoro voice policy.*

The full system runs interactively in `demo/server.py` (port 5004, ~23 GB VRAM) with toggles across all four LLM modes, TalkingHead 3D vs. 1/2/4-step FlowAvatar, empathic vs. mirror policy, two personas (`companion` and `support`), and a live affect/rate meter. Held-out clip replay samples from clips correctly classified by `q_φ` (34–39% of test clips). End-to-end WebSocket checks (`demo/e2e_test.py`) on angry vs. happy readings of *"That is exactly what happened"* mirror the conflict-set results, with warm stage latencies of ~50 ms (`q_φ`), 100–110 ms LLM time-to-first-token (`bhaavsetu`), 0.86–1.9 s for Kokoro first-sentence synthesis, and 77–170 ms for the first FlowAvatar frame after audio arrives. Recorded turn videos are available in [SHOWCASE.md](../submission/SHOWCASE.md).

---

## 4. Discussion, Limitations, and Future Work

Three practical lessons stand out from these experiments:
1. **Representation probing is not behavioral verification.** Ultravox's projected audio tokens encode emotion at 0.539 accuracy, yet its responses remain affect-blind on conflict items. Output-level conflict sets and likelihood bounds (`Î`) are needed to verify that a model actually uses paralinguistic cues.
2. **A shared latent is only used where it is non-redundant.** The LLM lacks prosody in text and extracts 0.14–0.27 nats (0.46 with prototypes) from `z`. The face DiT receives the same WavLM audio used to build `z` and therefore ignores `z`. To drive facial affect from `z_agent` under neutral TTS audio, Stage 3 training must decorrelate audio and expression (e.g., pairing expressive video and `z` with neutral TTS audio).
3. **Per-clip encoder noise limits soft-prompt imitation.** Rate control cleanly trades emotion accuracy against speaker leakage, but noisy single-clip `z` causes cross-entropy training to default toward generic empathy. Improving `q_φ` reliability (as indicated by the prototype gap) appears more effective than contrastive LLM objectives.

### Limitations and Next Steps
- **Dataset and judges:** CREMA-D contains acted English sentences that are lexically neutral; spontaneous affect, sarcasm, and Indic languages remain untested. Conflict-set scoring uses one LLM judge (Qwen2.5-7B) alongside `Î` without human evaluation, and multi-seed runs were limited to Stage 1 (`C = 2, 8`) and Stage 2 (`C = 4`).
- **Residual identity leakage:** Speaker-ID probing stays ~3× above chance, so compact `z` provides a bandwidth constraint rather than strict anonymization.
- **Data attribution:** CREMA-D is used under ODbL v1.0; sample clips and actor 1001 portrait frames in `submission/media/` are strictly for academic illustration ([LICENSES.md](LICENSES.md)). All models run locally on open weights.
- **Future work:** (1) Train a `z`-conditioned flow-matching TTS (F5-TTS + LoRA + MeanFlow) with `q_φ` read-back consistency; (2) decorrelate face training using neutral-audio/expressive-video pairs; (3) extend to Expresso and Indic emotional speech; and (4) preference-tune `g_ψ` on human empathy ratings.

---

## References

- Alemi, A., Fischer, I., Dillon, J., & Murphy, K. (2017). Deep Variational Information Bottleneck. *ICLR*.
- Burgess, C. P., et al. (2018). Understanding disentangling in β-VAE. *arXiv:1804.03599*.
- Cao, H., et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Trans. Affective Computing*.
- Chen, S., et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. *IEEE JSTSP*.
- Chen, Y., et al. (2024). F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching. *arXiv:2410.06885*.
- Chu, Y., et al. (2023). Qwen-Audio. *arXiv:2311.07919*.
- Fixie.ai (2024–2025). Ultravox v0.6.
- Ganin, Y., & Lempitsky, V. (2015). Unsupervised Domain Adaptation by Backpropagation. *ICML*.
- Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. *NeurIPS Workshop*.
- Lester, B., Al-Rfou, R., & Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. *EMNLP*.
- Li, X. L., & Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. *ACL*.
- Lin, G.-T., et al. (2024a). ParalinGPT. *ICASSP*.
- Lin, G.-T., et al. (2024b). Advancing Large Language Models to Capture Varied Speaking Styles. *ACL*.
- Lipman, Y., et al. (2023). Flow Matching for Generative Modeling. *ICLR*.
- Liu, X., Gong, C., & Liu, Q. (2023). Flow Straight and Fast: Rectified Flow. *ICLR*.
- Meta AI (2024). Llama 3.1.
- Peebles, W., & Xie, S. (2023). Scalable Diffusion Models with Transformers (DiT). *ICCV*.
- Peng, Z., et al. (2023). EmoTalk. *ICCV*.
- Qian, K., et al. (2019). AutoVC. *ICML*; Qian, K., et al. (2020). SpeechSplit. *ICML*.
- Qwen Team (2024). Qwen2.5.
- Tang, C., et al. (2024). SALMONN. *ICLR*.
- van den Oord, A., et al. (2018). Representation Learning with Contrastive Predictive Coding. *arXiv:1807.03748*.
- Vapnik, V., & Vashist, A. (2009). Learning using privileged information. *Neural Networks*.
- Zhang, D., et al. (2023). SpeechGPT. *EMNLP Findings*; Zhang, W., et al. (2023). SadTalker. *CVPR*.
- Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS*.
