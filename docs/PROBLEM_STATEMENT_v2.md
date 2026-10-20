# BhaavSetu: Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents

**Course Project — Deep Generative Models · Revised problem statement (v2, scoped revision of the submitted proposal)**

> This document revises the proposal I submitted. Sections 1–3 (use case, prior work, motivation) are unchanged. Section 4 sharpens the evaluation criteria into four research questions. Section 5 says exactly what was changed and why. Section 6 places the work in a product. Section 7 maps every proposal block and milestone to what is delivered.

---

## 1. The use case and vision (unchanged)

Human-computer interaction is shifting from turn-based text chat to real-time, face-to-face conversational agents. Startups such as Tavus, Workmate and 1mind already build "AI humans": multimodal video agents that use visual and acoustic cues to converse with emotional intelligence and low latency.

This ecosystem is optimised for the West. Its voices, avatars and language support rarely reflect Indian users. My long-term vision is a fully localised, real-time multimodal agent for Indian needs. It would speak Indic languages natively, look culturally representative, and understand the paralinguistic nuances of how Indian users speak, such as the urgency or sarcasm in a Hindi-English mixed sentence.

*"Oh great. Another meeting got added for tomorrow."* Depending on the delivery, this is genuine excitement or exhausted sarcasm. The agent must:
- capture the acoustic emotion;
- adjust its reasoning;
- change its synthetic voice;
- show the emotion on its face, in real time.

## 2. Related prior work (unchanged)

**Modular text cascade** (Speech → ASR → LLM → TTS → Avatar):
- *Advantage:* modularity. ASR, LLM, TTS and avatar can each be swapped (for example, an Indic ASR), and the components can be split between device and cloud.
- *Problem:* the text bottleneck. Once speech becomes text, emotion, hesitation and emphasis are gone. The LLM answers without seeing the affect, the TTS makes up a generic prosody, and the avatar gets no emotional cue.
- Text tags such as `[user sounds angry]` are lossy and discrete, and give no gradient path.

**End-to-end omni models** (speech-to-speech: MiniCPM-o, Freeze-Omni, and speech-LLMs such as Ultravox):
- They are monolithic.
- Adapting them to a new language needs large compute.

## 3. Motivation: the BhaavSetu approach (unchanged)

Keep the cheap modularity of the cascade, and add **a small, learned, rate-controlled generative channel z** next to the text. z carries *how* something was said, so the LLM, the voice and the face can all react to it. The ASR, LLM and avatar stay independently swappable, which is what makes Indic localisation affordable.

---

## 4. Research questions (sharpened from the proposal's §6 evaluation criteria)

Let *h* be frozen speech-encoder features, *t* the transcript, and z ∈ ℝ^d drawn from q_φ(z | h). The rate is *R* = E[KL(q_φ(z|h) ‖ 𝒩(0, I))] in **nats**. It is controlled by a capacity target C, using the objective β·|KL − C|.

| RQ | Question | Proposal criterion it answers |
|---|---|---|
| **RQ1: rate–distortion** | How many nats of z are needed before emotion comes through? Does conditioning the decoder on a neutral reference of the *same speaker* keep speaker identity out of z? | "Generative trade-offs", "Speaker leakage control" |
| **RQ2: present ≠ used** | Does an end-to-end speech-LLM (Ultravox: Whisper encoder → projector → Llama-3.1-8B) *encode* the user's emotion in its audio embeddings (high linear-probe accuracy) and still give affect-blind replies on a lexical/acoustic conflict set? Can a few-nat z, injected as soft prompts g_ψ(z) into the *same frozen LLM* behind a text cascade, close that gap? | "Paralinguistic responsiveness (content)" |
| **RQ3: per-consumer information budget** | With one shared z feeding several decoders, how many nats does each one need: LLM content, face animation, voice? We plot one rate–distortion curve per consumer. | "Paralinguistic preservation (delivery and visuals)" + "Generative trade-offs" |
| **RQ4: real-time decoding** | Does few-step (1-step reflow) distillation of the z-conditioned flow-matching animation decoder keep its z-conditioning at real-time latency? | Milestone 4 (1–2 step flow-matching distillation) |

**The novel contribution.** The proposal treated z as a link from the ASR to each downstream module. RQ3 treats it as a **shared bus** and measures how many nats each consumer needs. That tells a modular agent how much bandwidth to give the paralinguistic channel. It also matters for privacy, since only (t, z) has to leave the device.

## 5. Scope revision and rationale

| Block | Proposal | Revised | Why |
|---|---|---|---|
| Data | (unspecified; Expresso prepared in weeks 1–2) | **CREMA-D**: 7,442 clips, 91 speakers, 6 emotions, **12 lexically neutral sentences, each spoken in every emotion** | The parallel neutral text *is* the proposal's conflict set: same words, different delivery. A speaker-disjoint split (73/9/9) tests generalisation to new voices. The Expresso manifests and harness are kept as preliminary work. |
| Speech encoder | Whisper / IndicVoices | Whisper ASR for *t*. WavLM-base-plus layers 3/6/9/12 for *h*. Ultravox's Whisper-turbo encoder as the end-to-end reference. | WavLM middle layers carry prosody best. The same extractor drives the face model. |
| q_φ | β-VAE, KL in nats | As proposed. Capacity-controlled β-VAE with attentive-stats pooling. The decoder p(x \| z, s, t) reconstructs an utterance-level prosody vector, given a neutral reference **s** of the same speaker and the sentence **t**. An optional VIB term and a gradient-reversal speaker adversary are ablations. | "*Who* from the reference, *how* from z" makes speaker leakage measurable and controllable. |
| LLM + g_ψ | Frozen LLM, soft prompts, CE on target replies, synthetic emotional dialogues | As proposed. Frozen **Llama-3.1-8B-Instruct** (the same weights inside Ultravox), 8 soft-prompt vectors from g_ψ(z), CE (ℓ_content) on replies from a privileged teacher LLM that was told the true delivery. | Using the same frozen LLM as Ultravox makes RQ2 a controlled comparison. |
| Expressive decoder | z-conditioned **flow-matching TTS** (ℓ_style) + MeanFlow 1–2 step distillation | The z-conditioned **flow-matching decoder (ℓ_style) and its 1-step distillation now run on the animation channel**: a latent flow-matching talking-face DiT with a zero-initialised c_ω(z) adaLN path, classifier-free guidance on z, and reflow distillation. The voice (Kokoro-82M) gets z through an explicit prosody policy (speaking rate and style-vector blend). | LoRA-fine-tuning and distilling a 336M flow-matching TTS needs about 100 GPU-hours, which the remaining time can't cover. The same generative question (conditional flow matching on z, then few-step distillation) is answered on a 14M-parameter face decoder that trains in hours. Learned TTS conditioning (F5-TTS + MeanFlow) moves to Phase 2. |
| Animation decoder | Extension: keypoint-trajectory network driven by audio + z | **Promoted to core.** A latent flow-matching face, plus a 3-D TalkingHead avatar whose mood and blendshape intensities follow z. | A latent face replaces explicit keypoints; the generative model is the same kind. |
| Evaluation | Conflict set, emotion/F0 preservation, speaker leakage, R–D curve | All four, plus baselines: text-only (R = 0), discrete tag from p(e\|z), oracle tag, and Ultravox end-to-end. | Puts each result next to the simpler alternative. |

## 6. Product framing

BhaavSetu is also a product: **an emotion-aware, modular AI-avatar agent** for customer support and companionship, with a path to Indic languages. Each product claim is backed by a research question:

| Product promise | Backed by |
|---|---|
| **Empathy**: the reply, voice and face change with how the user spoke, not only what they said | RQ2, RQ3 |
| **Modularity**: ASR, LLM, TTS and avatar can each be swapped without retraining the others; the demo switches them live | Architecture (frozen components + small adapters) |
| **Privacy / edge split**: only the transcript and a few-nat z, which carries far less voice identity than audio features, need to leave the device | RQ1 (rate + speaker leakage) |
| **Real time**: a per-stage latency budget; one-step face decoding | RQ4 |

The demo is a browser app with:
- persona selection (support agent, home companion);
- an LLM-mode toggle (**Ultravox / text-only / tag / BhaavSetu**);
- an avatar toggle (**3-D TalkingHead / flow-matching face**);
- a live affect meter (emotion posterior + nats of the current utterance);
- per-stage latency readouts.

See [PRODUCT.md](PRODUCT.md).

## 7. Traceability: proposal → delivered

| Proposal item | Delivered as | Status |
|---|---|---|
| Block 1: speech encoder | Whisper ASR + WavLM features *h*; Ultravox encoder as reference | as proposed |
| Block 2: q_φ β-VAE, KL in nats | Capacity-controlled β-VAE, C ∈ {0.5 … 32} sweep | as proposed |
| Block 3: soft prompts g_ψ, ℓ_content | g_ψ into frozen Llama-3.1-8B, one per C, conflict-set evaluation | as proposed |
| Block 4: flow-matching TTS on z + MeanFlow | ℓ_style flow matching + 1-step reflow on the **face** decoder; Kokoro with a z-driven prosody policy | **revised** (compute); learned TTS → Phase 2 |
| Block 5: animation decoder (extension) | z-conditioned latent flow-matching face + TalkingHead 3-D mood | **promoted** to core |
| M1: text baseline + harness | Text-only mode in the live system; `bhaavsetu/eval` harness (WER, UTMOS, SIM, emotion2vec, F0/energy) | done |
| M2: q_φ + β-VAE loop | RQ1 | done in this revision |
| M3: g_ψ (+ c_ω) on synthetic emotional dialogues | RQ2/RQ3 (g_ψ); c_ω on the face decoder | done in this revision |
| M4: 1–2 step flow-matching distillation | RQ4 (reflow on the face decoder) | revised target |
| Final: R–D curve, distillation ablations, browser demo | R–D curves (intrinsic + per consumer), 1-step vs 4-step, live browser demo with avatar | done in this revision |
| Phase 2: Indic expansion, on-device | Roadmap; the interfaces are language-keyed and the components are swappable | future |
