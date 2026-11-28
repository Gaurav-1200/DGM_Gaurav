# BhaavSetu: Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents

**Course Project — Deep Generative Models · Revised Problem Statement (v2)**

> This document records the scope revision between the initial proposal ([PROBLEM_STATEMENT.MD](../PROBLEM_STATEMENT.MD)) and the final implementation ([REPORT.md](REPORT.md)). Sections 1–3 summarize the motivating problem, Section 4 formalizes the four research questions, Section 5 details what changed and why, and Section 6 maps each proposal block to what was delivered.

---

## 1. Use Case and Vision

Voice agents are shifting from text chat toward real-time multimodal interaction. Existing systems are largely optimized for Western languages and accents, whereas our broader goal is a modular architecture adaptable to Indian users and Indic languages—handling mixed-language prosody such as sarcasm or urgency in utterances like *"Oh great. Another meeting got added for tomorrow."* An affect-aware agent needs to capture acoustic emotion, adjust its textual response, adapt its voice delivery, and reflect that state visually.

## 2. Related Prior Work

**Modular text cascade** (`Speech → ASR → LLM → TTS → Avatar`):
- *Advantage:* Each block can be swapped independently (e.g., plugging in an Indic ASR) or split across device and cloud.
- *Limitation:* Converting speech to text strips away emotion, hesitation, and emphasis before reaching the LLM, TTS, or avatar. Discrete text tags (`[user sounds angry]`) are coarse and offer no continuous representation for downstream synthesis.

**End-to-end omni models** (`Speech-to-Speech`, e.g., MiniCPM-o, Freeze-Omni, Ultravox):
- Couple acoustic and language components inside a single model and require heavy compute to adapt to new languages or voices.

## 3. Motivation

Keep the modularity of a cascaded pipeline while adding **a small, rate-controlled paralinguistic latent `z`** alongside the transcript `t`. `z` carries *how* an utterance was spoken so the LLM, voice policy, and face generator can react while keeping all large models frozen and swappable.

---

## 4. Research Questions

Let `h` denote frozen speech-encoder features, `t` the transcript, and `z ∈ ℝ^d` drawn from `q_φ(z | h)`. The rate is `R = E[KL(q_φ(z | h) ‖ N(0, I))]` in nats, controlled via `β · |KL − C|`.

| RQ | Question | Proposal criterion |
|---|---|---|
| **RQ1: rate–distortion & leakage** | How many nats of `z` are needed before emotion becomes decodable, and does conditioning the decoder on a neutral reference from the same speaker keep identity out of `z`? | "Generative trade-offs", "Speaker leakage control" |
| **RQ2: present ≠ used** | Does Ultravox (Whisper encoder → projector → Llama-3.1-8B) linearly encode emotion in its audio tokens yet produce affect-blind replies on a conflict set? Can soft prompts `g_ψ(z)` into the same frozen Llama close that gap? | "Paralinguistic responsiveness (content)" |
| **RQ3: per-consumer budget** | When one shared `z` feeds multiple consumers (LLM and face animation), how many nats does each consumer actually use? | "Paralinguistic preservation" + "Generative trade-offs" |
| **RQ4: real-time decoding** | Does 1-step reflow distillation preserve `z`-conditioning and visual fidelity in the flow-matching face decoder? | Milestone 4 (1–2 step distillation) |

---

## 5. Scope Revision and Rationale

| Block | Original proposal | Final implementation | Rationale |
|---|---|---|---|
| **Data** | Unspecified (Expresso prepared in Week 1) | **CREMA-D**: 7,442 clips, 91 actors, 6 emotions, 12 lexically neutral sentences | Parallel neutral text across 6 emotions forms a clean conflict set; speaker-disjoint split (73/9/9) tests unseen voices. Expresso manifests and harness are kept as Milestone 1 work. |
| **Speech encoder** | Whisper / IndicVoices | Whisper ASR (`t`), WavLM-base-plus layers 3/6/9/12 (`h`), Ultravox Whisper-turbo as reference | Middle WavLM layers carry prosody well and match the face model's audio features. |
| **Paralinguistic encoder `q_φ`** | β-VAE, KL in nats | Capacity-controlled β-VAE with attentive stats pooling; decoder `p(x \| z, s, t)` conditioned on neutral speaker ref `s` and text `t` (+ VIB and GRL ablations) | Conditioning on `s` and `t` isolates delivery in `z` and makes speaker leakage directly measurable. |
| **LLM + `g_ψ`** | Frozen LLM (Qwen3-1.7B), soft prompts, synthetic dialogues | Frozen **Llama-3.1-8B-Instruct** (matching Ultravox weights), 8 soft prompts from `g_ψ(z)`, privileged-teacher CE (`ℓ_content`) + InfoNCE variant | Using the exact same Llama weights as Ultravox keeps RQ2 controlled. |
| **Expressive decoder** | `z`-conditioned **F5-TTS** (`ℓ_style`) + MeanFlow distillation | `ℓ_style` flow matching and 1-step reflow run on the **talking-face DiT** (`c_ω(z)` + CFG on `z`); Kokoro-82M TTS uses an explicit prosody policy | LoRA fine-tuning and distilling 336 M F5-TTS (~100 GPU-hours) exceeded single-GPU time; the 14.3 M face DiT tests the same flow-matching + distillation recipe in hours. Learned `z`-TTS moves to future work. |
| **Animation decoder** | Extension: keypoint network | **Promoted to core:** latent flow-matching face (`flowavatar`) + 3D TalkingHead mood/lip-sync | Latent flow matching replaces explicit keypoints and anchors RQ3/RQ4. |
| **Evaluation** | Conflict set, preservation, speaker leakage, R–D curve | All four, plus `text_only`, `tag_pred`, `tag_oracle`, `ultravox`, and judge-free `Î` | Compares learned `z` directly against discrete tags and end-to-end audio LLMs. |

---

## 6. Proposal Traceability

| Proposal item | Delivered as | Status |
|---|---|---|
| Block 1: Speech encoder | Whisper ASR + WavLM features `h`; Ultravox encoder reference | Delivered as proposed |
| Block 2: `q_φ` β-VAE (KL in nats) | Capacity sweep `C ∈ {0.5…32}`, speaker-ref decoder, VIB & GRL ablations | Delivered as proposed |
| Block 3: Soft prompts `g_ψ`, `ℓ_content` | `g_ψ` into frozen Llama-3.1-8B, conflict set & `Î` evaluation | Delivered as proposed |
| Block 4: Flow-matching TTS + MeanFlow | `ℓ_style` flow matching + 1-step reflow on **face** decoder; Kokoro prosody policy | Revised target (compute); learned TTS → future work |
| Block 5: Animation decoder (extension) | `z`-conditioned latent flow-matching face + TalkingHead 3D | Promoted to core |
| M1: Text baseline & eval harness | `text_only` baseline + `bhaavsetu/eval` harness on Expresso | Done |
| M2–M4 & Final demo | R–D curves, conflict set, consumer budgets, 1-step reflow, live WebSocket demo | Done |
