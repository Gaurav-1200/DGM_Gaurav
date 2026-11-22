# BhaavSetu: Final Report

**Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents**

g-gaurav0 · DGM course project · revision v2 (see [PROBLEM_STATEMENT_v2.md](PROBLEM_STATEMENT_v2.md) for how this maps onto the submitted proposal)

---

## Abstract

Modular voice agents (ASR → LLM → TTS → avatar) are easy to build, swap and deploy, but they drop everything about *how* the user spoke. End-to-end speech LLMs keep the audio but lock every component together.

BhaavSetu sits between the two. It learns a **compact paralinguistic latent z** with a capacity-controlled β-VAE (q_φ), so the information bus is measured and set in nats, and it injects z into every downstream generator:
- a **frozen** Llama-3.1-8B, through k = 8 learned soft prompts (g_ψ);
- a **flow-matching face generator**, through a zero-initialised adaLN conditioning branch c_ω(z) with classifier-free guidance on z;
- a TTS and 3-D-avatar expression policy.

On CREMA-D, where 12 fixed sentences are each spoken in 6 emotions so that only the delivery differs, we ask four questions: how many nats are needed (RQ1); whether an end-to-end model that *has* the information *uses* it (RQ2); how many nats each consumer needs (RQ3); and whether the conditioning survives few-step sampling (RQ4).

**Findings.**
- **RQ1: very little rate is needed, and the speaker reference matters.** Half a nat of z already decodes emotion of unseen speakers as well as a 74-dimensional prosody vector (0.48 vs 0.46, chance 0.17). Accuracy reaches 0.56 at C ≥ 16, against 0.63 for WavLM itself. Conditioning the decoder on a neutral clip of the same speaker is what keeps identity out of z: without it, the speaker similarity gap triples.
- **RQ2: present is not used.** Ultravox's own LLM input tokens linearly encode emotion (0.54). Yet on the conflict set its replies are indistinguishable from text-only (recoverability 0.160 vs 0.167). A 4-nat z through soft prompts into the frozen LLM changes the reply as often as an explicit emotion tag (distinct-reply rate 0.17 → 0.60). It raises judged appropriateness from 3.64 to 4.04 ± 0.03 (3 seeds), close to a predicted tag's 4.18. But most of that is *generic empathy*: the emotion recoverable from the reply is 0.20, against 0.33 for the teacher.
- **RQ3: consumers spend only non-redundant nats.** On held-out text, the LLM's replies reflect 0.17 ± 0.004 nats of delivery at C = 4 and 0.27 at C = 16, against 1.49 for the teacher. Prototype z raises the C = 16 figure to 0.46, and a contrastive objective does not help, so the bottleneck is per-clip encoder noise. The face uses about 0 nats: it already hears the audio z was computed from.
- **RQ4: the conditioning survives one step.** Reflow distillation makes the z-conditioned face 11.5× faster (2.1 ms per 320 ms window), with no loss of emotion accuracy (0.51 vs 0.46) and closer latents (MSE 0.59 vs 0.72).
- **Voice is the weak channel.** A hand-set Kokoro policy moves prosody, but our own encoder cannot detect it.
- **System.** Everything runs as one live, toggleable demo.

---

## 1. Problem and motivation

This section is unchanged from the proposal. When we hear speech we take in two streams: *what* is said (lexical content) and *how* it is said (prosody, voice quality, emotion). Cascaded agents turn speech into text with ASR, so the second stream never reaches the LLM. Their replies are fluent but tone-blind, and the downstream TTS and avatar cannot respond to how the user sounded.

The proposal's thesis is that the missing stream can be carried by a **compact, interpretable latent z**, whose rate is measured in nats, that plugs into frozen components through small adapters. Modularity is kept: any block can be swapped without retraining the others.

## 2. Method

### 2.1 Data: CREMA-D as a lexical/acoustic conflict set

CREMA-D has 7,442 clips from 91 actors. Each actor speaks 12 lexically neutral sentences (e.g. *"It's eleven o'clock"*, *"That is exactly what happened"*) in six emotions. Because the words are fixed and only the delivery varies, any difference in an agent's reply to the same sentence *must* come from paralinguistics.

- We split by speaker (73 / 9 / 9 actors, seed 1337), so every test result is on **unseen speakers**.
- Three sentences (TIE, IWW, ITH) are held out from LLM training.
- 20 further everyday ambiguous utterances (e.g. *"Another meeting got added."*) are held out as set B.

### 2.2 q_φ: capacity-controlled paralinguistic β-VAE (proposal block 2)

The input h is a learned softmax mix of WavLM-base-plus layers {3, 6, 9, 12} (frozen). Attentive statistics pooling turns it into q_φ(z | h) = N(μ, diag σ²), with d = 16.

The decoder reconstructs a paralinguistic target x, made of the 74-d F0/energy statistics and contours plus the pooled layer-9 mean, from

  p_θ(x | z, s, t),  where s = mean x of the *same speaker's neutral clips* (leave-one-out) and t = the sentence.

Because the decoder is already given who is speaking (s) and what is said (t), z only needs to encode **how it deviates**. This is how the proposal's speaker-leakage concern is addressed architecturally.

The rate is controlled exactly with the capacity objective of Burgess et al.:

  L₁ = E_q[−log p_θ(x | z, s, t)] + β · | KL(q_φ(z|h) ‖ N(0, I)) − C |,  β = 50,  KL in nats.

Variants:
- **VIB**: + λ · CE(e | z) with a linear emotion head; this makes z an information bottleneck for emotion.
- **no-s**: the decoder gets no speaker reference.
- **adv**: a gradient-reversal speaker classifier on z.

The sweep covers C ∈ {0.5, 1, 2, 4, 8, 16, 32} nats.

### 2.3 g_ψ: soft prompts into a frozen LLM (proposal block 3, ℓ_content)

The user turn is rendered as `[Delivery cues: ⟨p₁⟩…⟨p₈⟩] <transcript>`. The eight placeholder embeddings are overwritten with

  g_ψ(z) = P₀ + MLP(z) ∈ ℝ^{8×4096}.

P₀ is initialised from a descriptive phrase, and the MLP's last layer is zero-initialised. At step 0 the frozen LLM therefore behaves exactly as with plain text, which we verify with a unit test.

**Synthetic emotional dialogues.** The training data is generated with a privileged teacher: the same frozen Llama, told the emotion in words. It answers 89 ambiguous texts × 6 emotions × 3 samples. g_ψ is trained with next-token cross-entropy on the teacher's reply (ℓ_content). The input z ~ q_φ(z | h) comes from a *random real CREMA-D clip* of that emotion. This is a form of **learning using privileged information**: the student must recover from a few nats of z what the teacher was told outright.

**Contrastive variant.** Cross-entropy alone can be lowered without reading z, by imitating the teacher's average reply. The InfoNCE variant (`--contrast 2`) therefore also scores each teacher reply under N = 2 *mismatched* deliveries, using z drawn from clips of other emotions. It adds

  λ · (−log softmax over {matched, mismatched} of the sequence log-likelihood), with λ = 0.1.

This term is lowest only when the reply is more likely under its own delivery than under the others. Scoring 3× the sequences forces batch 5 instead of 16, so a plain-CE run at the same batch size and step count (1,200) is the control.

### 2.4 z-conditioned flow-matching face (proposal blocks 4–5, ℓ_style)

The face decoder is a latent conditional-flow-matching DiT, from the author's earlier flowavatar project. It generates 8-frame windows of 4×8×8 face-VAE latents for a 64×64 mouth region, conditioned on WavLM audio features and an identity token. Training uses the rectified-flow objective

  ℓ_style = E_{t, x₀, x₁} ‖ v_θ(x_t, t | a, id, z) − (x₁ − x₀) ‖²,  where x_t = (1 − t) x₀ + t x₁.

We add c_ω(z), a zero-initialised 2-layer MLP whose output is added to the per-frame conditioning that drives every adaLN block. z is dropped with p = 0.1 and replaced by a learned null embedding, so the sampler can apply **classifier-free guidance on z alone**:

  v = v_∅ + s_a (v_{a,∅z} − v_∅) + s_z (v_{a,z} − v_{a,∅z}).

Here s_z = 0 ignores z, s_z = 1 is plain conditioning, and s_z > 1 exaggerates the affect. A **no-z control** is fine-tuned identically with z always dropped, so any gain is attributable to z rather than to the extra CREMA-D training.

**Few-step distillation (RQ4).** The guided sampler costs 3 network passes per Euler step, so 4 steps cost 12 passes per window. We distil it with **online reflow**:
- the frozen z-model draws x̂₁ = Sample₄(x₀ | a, id, z) with s_a = 2 and s_z = 1.5;
- a student initialised from it is trained on the straight path between x₀ and x̂₁ (same ℓ_style form, with target x̂₁ − x₀).

The guidance is baked into the student, so one Euler step is a single forward pass.

### 2.5 Voice and 3-D avatar (z_agent policy)

The agent's own target affect z_agent is the z-space **prototype** of an agent emotion: the mean posterior over training clips of that emotion. It is chosen by an empathic policy (angry → calm, sad → gentle, happy → happy) or by a mirror policy.

z_agent drives:
- the flow-matching face, directly;
- TalkingHead's mood;
- Kokoro's speaking rate and a style-vector blend toward a second voice.

The TTS conditioning is a documented policy, not learned. The proposal's learned z-TTS (F5 + MeanFlow) is moved to Phase 2; see §5.

### 2.6 Baselines

| system | what the LLM sees | rate |
|---|---|---|
| text_only | transcript | 0 |
| tag_pred | transcript + "[The user sounds X.]", X = argmax p(e \| z) | ≤ log 6 = 1.79 nats |
| tag_oracle | transcript + true emotion (the teacher; upper bound) | — |
| ultravox | raw audio, end to end (Ultravox v0.6, *same* Llama-3.1-8B weights) | ∞ |
| **bhaavsetu@C** | transcript + g_ψ(μ_φ(h)) | ≤ C |

**Judge.** Qwen2.5-7B-Instruct, a different model family from the generator. For each (text, reply) it gives:
1. **recoverability**: it guesses the user's emotion from the reply alone (6-way);
2. **appropriateness**: a 1–5 rating given the true delivery.

We also report the **distinct-reply rate**: the fraction of the six deliveries of the same (speaker, sentence) that get different replies.

### 2.7 A judge-free measure of how much delivery the reply reflects

LLM judges are noisy and share the generator's biases, so we also score the bridge with the frozen LLM's own likelihoods. Take a held-out text x, the teacher's reply y_e for emotion e, and the six conditionings c_e' = g_ψ(z_e') (z_e' from a random test-actor clip of emotion e'). Then

  Î = E_{x,e} [ log p(y_e | x, c_e) − log (1/6) Σ_{e'} p(y_e | x, c_e') ].

This is a lower bound in the style of InfoNCE on I(reply; delivery | text), in nats, bounded above by log 6 = 1.79. It is 0 for text-only and largest for the teacher itself (the tag_oracle row, where c_e' is the emotion written as text). Comparing Î across capacities C asks directly how many of z's nats the LLM turns into reply content (RQ3).

---

## 3. Results

Everything is measured on the 9 **unseen test actors**. The full tables are in [reports/results/](../reports/results/), and every run (including failed ones) is in [EXPERIMENTS.MD](EXPERIMENTS.MD).

### RQ1: How many nats does emotion need, and does speaker identity leak?

![R–D curves](../reports/figures/rd_curve.png)

*Left: a 6-way linear emotion probe on μ_φ, fit on train actors and scored on test actors. Middle: a 9-way speaker-ID probe within the test actors (fit on 8 sentences, scored on 4 others; chance 0.11). Right: prosody reconstruction error.*

| representation | rate (nats) | emotion probe ↑ | speaker-ID ↓ |
|---|---:|---:|---:|
| text only (chance) | 0 | 0.171 | 0.111 |
| **z, β-VAE, C = 0.5** | 0.51 | 0.459 | 0.366 |
| **z, β-VAE + VIB, C = 0.5** | 0.51 | 0.481 | 0.301 |
| z, VIB, C = 4 | 4.00 | 0.484 | 0.417 |
| z, VIB, C = 16 | 16.0 | 0.560 | 0.361 |
| z, VIB, C = 32 | 32.0 | 0.561 | 0.449 |
| 74-d prosody vector | — | 0.463 | 0.389 |
| raw WavLM-L9 (768-d) | ∞ | 0.630 | 0.810 |
| Ultravox audio tower (1280-d) | ∞ | 0.648 | — |
| Ultravox LLM-space audio tokens (4096-d) | ∞ | 0.539 | — |

Findings:
1. **Half a nat (0.72 bits) already carries as much linearly decodable emotion as the full 74-d prosody vector.** It reaches 0.46–0.48 against 0.17 for chance. The curve then rises slowly to 0.56 at 16 nats and saturates, about 0.07 below raw WavLM. At low rate z uses only 1–2 active dimensions, which behave like an arousal axis. The proposal hypothesised that "a small latent suffices"; we find the knee of the curve is below one nat.
2. **The neutral-reference decoder keeps most speaker identity out of z.** Speaker-ID accuracy from z is 0.28–0.47, compared with 0.81 from the raw features it was computed from. That is still above chance (0.11), so some identity remains. The cosine analysis agrees: same-emotion pairs are 0.37–0.46 more similar than different-emotion pairs, while same-speaker pairs are only 0.06–0.11 more similar. For raw WavLM the two gaps are about equal (0.11 versus 0.09). For the hand-crafted prosody vector the speaker gap is the larger one (0.15 for emotion versus 0.22 for speaker).
3. **Distortion falls with rate** (prosody MSE 0.55 → 0.48), but the curve is not smooth between 4 and 8 nats. Part of the reconstruction target is the 768-d WavLM block, and extra rate is spent there first.
4. The VIB emotion term changes the curve little at this scale. Its built-in linear head is weaker than a post-hoc probe (0.35–0.43): it was trained on stochastic samples of z, and this becomes the confidence floor of the `tag_pred` baseline below.

**Ablations and seeds.** Full table: [rd_table.md](../reports/results/rd_table.md).

| variant | C | emotion probe ↑ | speaker-ID ↓ | emo cos-gap ↑ | spk cos-gap ↓ | prosody MSE |
|---|---:|---:|---:|---:|---:|---:|
| β-VAE with speaker reference s | 4 / 16 | 0.484 / 0.539 | 0.375 / 0.356 | 0.41 / 0.36 | **0.068 / 0.107** | 0.514 / 0.477 |
| **no s** (decoder not told who speaks) | 4 / 16 | 0.492 / 0.519 | 0.426 / 0.523 | 0.29 / 0.21 | **0.235 / 0.239** | 0.429 / 0.332 |
| + gradient-reversal speaker adversary | 4 / 16 | 0.474 / 0.538 | 0.384 / 0.394 | 0.41 / 0.36 | 0.071 / 0.110 | 0.518 / 0.475 |

| family | C | seeds | emotion probe | speaker-ID |
|---|---:|---:|---:|---:|
| unsup | 2 | 3 | 0.483 ± 0.014 | 0.323 ± 0.032 |
| unsup | 8 | 3 | 0.484 ± 0.016 | 0.406 ± 0.044 |
| VIB | 2 | 3 | 0.482 ± 0.016 | 0.392 ± 0.062 |
| VIB | 8 | 3 | 0.519 ± 0.020 | 0.380 ± 0.016 |

5. **The speaker reference is what keeps identity out of z.** Remove s and z starts encoding the speaker: the same-speaker cosine gap triples (0.07 → 0.24) and the emotion gap shrinks (0.41 → 0.21–0.29). The reconstruction error *drops* (0.51 → 0.33–0.43), because spending rate on "who" is the cheapest way to reconstruct x when the decoder is not told. This is the architectural argument of the proposal, now measured.
6. **An adversary adds nothing on top of s.** Gradient reversal leaves every number within seed noise. Once the decoder is told who is speaking, there is little speaker information left in z for the adversary to remove.
7. **Seed noise is about ±0.015 on the emotion probe and ±0.03–0.06 on speaker-ID.** Differences among C ≤ 8 runs (0.46–0.50) are therefore within 2σ. The step up at C ≥ 16 (0.54–0.56) is real.

### RQ2: Is the information *present* in an end-to-end model, and is it *used*?

**Present.** A linear probe on Ultravox v0.6's own audio tokens (mean-pooled) decodes the emotion of unseen speakers with **0.648** accuracy at the audio-tower output and **0.539** at the projector output, which is exactly the sequence the Llama backbone reads. The paralinguistic information therefore reaches the LLM's input at roughly the level of a 16-nat z.

**Used?** We ran the conflict-set evaluation: 282 items, of which 162 are real test-actor audio (set A) and 120 are held-out texts paired with test-actor z (set B). The judge is Qwen2.5-7B. Full table: [conflict_table.md](../reports/results/conflict_table.md).

| system | rate | recoverability ↑ (chance 0.167) | appropriateness ↑ (1–5) | approp. on neutral items | distinct replies ↑ |
|---|---:|---:|---:|---:|---:|
| text_only | 0 | 0.167 | 3.64 | 4.70 | 0.17 |
| **ultravox** (audio end to end, set A) | ∞ | **0.160** | **3.62** | 4.70 | 0.48 |
| tag_pred (q_φ head → words) | ≤ 1.79 | 0.216 | 4.18 | 3.57 | 0.61 |
| bhaavsetu@C1 | 1 | 0.174 | 4.01 | 3.85 | 0.64 |
| bhaavsetu@C4 | 4 | 0.206 | 4.02 | 3.49 | 0.60 |
| bhaavsetu@C16 | 16 | 0.177 | 4.13 | 3.81 | 0.66 |
| tag_oracle (teacher) | — | 0.333 | 4.61 | 4.21 | 0.96 |

**Seeds and the contrastive variant (C = 4, all 282 items).**

| bridge | recoverability ↑ | appropriateness ↑ | approp. on neutral items | distinct replies ↑ |
|---|---:|---:|---:|---:|
| CE, batch 16: mean ± std over 3 seeds | 0.199 ± 0.013 | 4.04 ± 0.03 | 3.83 ± 0.32 | 0.60 ± 0.01 |
| CE + InfoNCE (N = 2, λ = 0.1), batch 5 | 0.191 | 4.05 | 4.19 | 0.54 |

1. **Present ≠ used: confirmed for Ultravox.** Its replies are indistinguishable from text-only on every judged metric (recoverability 0.160 vs 0.167; appropriateness 3.62 vs 3.64). Yet a linear probe reads 0.65 emotion accuracy from its audio encoder and 0.54 from the very tokens the LLM consumes. For the sentence *"That is exactly what happened"*, the angry, disgusted, fearful, happy and neutral readings all get the identical reply. End-to-end training on content-dominated data has taught the LLM to ignore the paralinguistic part of its input.
2. **A few nats through g_ψ change the reply as often as an explicit emotion tag does.** The distinct-reply rate is 0.60–0.66 against 0.61 for tag_pred. Appropriateness rises from 3.64 to 4.0–4.1, about 85 % of the way to tag_pred (4.18). All of this happens with the LLM frozen and no emotion label anywhere at inference.
3. **But what CE imitation learns is mostly *generic empathy*.** Recoverability from the reply is only 0.17–0.21; even the oracle reaches just 0.33 under this judge, so the task is hard. Appropriateness on *neutral* items falls (4.70 → 3.5–3.9). Reading the replies explains it: the bridge has moved every z toward the teacher's *average* style ("I'm so sorry to hear that…") and varies around it. With a noisy z, imitating the average teacher reply is the cheapest way to lower the cross-entropy. This motivates the contrastive objective below.
4. **These findings are stable across seeds.** Over three seeds of the C = 4 bridge, recoverability, appropriateness and the distinct-reply rate vary by ±0.01–0.03. Appropriateness on neutral items is the noisy column (3.49–4.13).
5. **The contrastive objective does not fix generic empathy.** Its judged metrics are inside the seed range, except that the distinct-reply rate is lower (0.54 vs 0.60) and appropriateness on neutral items is higher (4.19). That pattern means *less* delivery-specific variation, not more. RQ3 shows why on the likelihood side.

### RQ3: How many nats does each consumer use?

The z bus is shared. Each consumer can use at most C nats of it, and we measure how much it actually does use.

![RQ3 budget](../reports/figures/rq3_budget.png)

**LLM (judge-free, §2.7).** We scored 276 held-out teacher replies (texts never seen by g_ψ) under the six deliveries, using 4 unseen-speaker clips per emotion:

| conditioning | Î(reply; delivery \| text), nats ↑ | 6-way acc | Î, z = emotion prototype |
|---|---:|---:|---:|
| text only | 0 | 0.167 | — |
| g_ψ, C = 1 | 0.135 ± 0.036 | 0.351 | 0.161 |
| g_ψ, C = 4 | 0.171 ± 0.035 | 0.344 | 0.197 |
| g_ψ, C = 16 | 0.271 ± 0.050 | 0.428 | 0.460 |
| teacher (emotion as words) | 1.485 ± 0.029 | 0.888 | — |

**C = 4 variants.** These separate training randomness, batch size and the contrastive term:

| bridge (C = 4) | Î, nats ↑ | 6-way acc | matched NLL ↓ | NLL gain vs anchor |
|---|---:|---:|---:|---:|
| CE, batch 16, 600 steps: 3 seeds | 0.171 / 0.167 / 0.164 (mean 0.167 ± 0.004) | 0.344 / 0.337 / 0.326 | 18.0 | 9.7–10.5 |
| CE, batch 5, 1,200 steps (control) | 0.116 ± 0.039 | 0.304 | 17.76 | 10.5 |
| CE + InfoNCE, batch 5, 1,200 steps | 0.079 ± 0.030 | 0.275 | 18.79 | 8.9 |

- **The LLM uses a small, growing fraction of the bus.** The emotion information reflected in the replies grows with capacity (0.14 → 0.17 → 0.27 nats), but it stays far below both the rate of z and the teacher's 1.49 nats. Prototype z, which removes per-clip encoder noise, roughly doubles Î at C = 16 (0.46). So part of the gap is q_φ's noise on single unseen-speaker clips, and part is the bridge.
- **Most of what g_ψ learned is delivery-independent.** Relative to its text-only initial state, g_ψ lowers the reply NLL by about 10 nats per reply. Only 0.1–0.3 nats of that depends on *which* delivery was heard; the rest is the teacher's style. This is the likelihood-side view of the "generic empathy" finding in RQ2.
- **Seed noise is small next to the capacity effect.** Three C = 4 seeds give Î = 0.167 ± 0.004 nats. The C = 4 → 16 step (+0.10 nats) is far outside that spread, although C = 16 is a single run with its own evaluation standard error of 0.05. The C = 1 → 4 step (+0.04) is within one evaluation standard error.
- **Contrastive training is a negative result, and most of its apparent drop is the batch size.** Cutting the batch from 16 to 5 already lowers Î from 0.167 to 0.116. Adding InfoNCE lowers it further to 0.079, which is within one standard error, and costs 1 nat of matched NLL.
  - The InfoNCE loss itself stays close to chance (≈ 1.0 against log 3 ≈ 1.10) for the whole run. With a single noisy unseen-speaker z per reply, the bridge cannot make the matched delivery reliably more likely than the mismatched ones. The only way left to lower the loss is to flatten the reply distribution.
  - So the bottleneck is the *encoder's* per-clip reliability (q_φ's emotion head reads 0.34 on set A), not the bridge objective. Prototype z, which removes that noise, is the larger lever (0.46 at C = 16).
- **Estimator note.** With a single clip per emotion the plug-in Î is *negative* (−0.03 to −0.15). The log-mean-exp over six heavy-tailed sequence likelihoods is dominated by the luckiest clip. Marginalising z over clips, which is the correct p(y | t, e′), fixes this. We keep the one-clip numbers in [llm_ce_summary.json](../reports/results/llm_ce_summary.json) as a cautionary row.

**Face (same 150 validation clips, 4 guided steps).** Two measures:
- **emotion acc**: the generated face, driven by the clip's own audio, read by the latent classifier;
- **follow-z**: z swapped for the prototype of a *different* emotion, and how often the face then reads as z's emotion rather than the audio's.

| model | z used | emotion acc ↑ | follow-z ↑ | latent MSE |
|---|---|---:|---:|---:|
| flowavatar base (no CREMA-D fine-tune) | — | 0.487 | 0.100 | 0.736 |
| no-z control (same fine-tune, z always dropped) | — | 0.473 | 0.113 | 0.729 |
| z-model, C = 4, s_z = 1 / 2 / 3 | 4 nats | 0.487 / 0.460 / 0.473 | 0.113 / 0.140 / 0.146 | 0.725 |
| z-model, C = 16, s_z = 1 / 2 / 3 | 16 nats | 0.480 / 0.500 / 0.493 | 0.120 / 0.133 / 0.193 | 0.728 |
| z-model, C = 4 / 16, s_z = 0 (z ignored) | — | 0.473 / 0.447 | 0.106 / 0.106 | 0.735 |

- **The face uses essentially none of the bus.**
  - With z, emotion accuracy is 0.46–0.50. The no-z control is at 0.47 and the base model at 0.49.
  - Every difference is inside the noise. That noise is ±0.04 binomial at n = 150, plus up to ±0.06 between two evaluation runs of the *same* model, because the latent classifier is retrained (see EXPERIMENTS E6).
  - The face follows a swapped z on 0.11–0.15 of clips, against 0.11 for the no-z control.
  - The one exception is C = 16 at the strongest z guidance (s_z = 3): 0.19. That is about 2σ in a single run, a hint at most.
- **This is not a training failure.** c_ω is no longer at its zero initialisation (its last layer has weight norm 3.15), and the z-model's velocity loss is lower than the no-z control's (0.4525 vs 0.4542).
- **It is an information argument.** In training, z = μ_φ(h) is computed from *the same audio* that the face already receives as WavLM features. So I(z; face | audio) ≈ 0: z can tell the face nothing that the audio has not already told it. The 64 × 64 mouth region also carries less affect than the full face. The flowavatar base model already reads 0.47 of the emotion from audio alone, against a 0.80 ceiling.
- **Lesson for the bus.** A consumer only spends nats of z that are *not* redundant with its other inputs. The LLM gets text, which has no delivery, and uses 0.1–0.3 nats. The face gets audio, which contains the delivery, and uses about 0. To make the face follow z_agent when it is driven by neutral TTS audio (the demo case), training must decorrelate the two: pair one clip's video and z with another clip's audio, for example TTS re-synthesis of the transcript. We list this as Phase 2. In the demo, TalkingHead's mood carries the visible expression, and the flowavatar face carries lip-sync.

### RQ4: Does the z-conditioned face survive few-step sampling?

We evaluated 150 validation clips, generated from their own audio, identity and z. A latent-space emotion classifier, trained on ground-truth face latents, reads 0.805 on held-out ground truth: that is the ceiling. Latent MSE is measured against the ground-truth latents. Timings are per 8-frame window (320 ms of video) on an A6000, measured with CUDA synchronisation.

| sampler | network passes / window | emotion acc ↑ | latent MSE ↓ | ms / window ↓ |
|---|---:|---:|---:|---:|
| z-model, 4 Euler steps, CFG (s_a = 2, s_z = 2) | 12 | 0.460 | 0.722 | 24.3 |
| z-model, 2 steps, same CFG | 6 | 0.473 | 0.702 | 12.2 |
| z-model, 1 step, same CFG | 3 | 0.533 | 0.955 | 6.2 |
| **reflow student, 1 step** | **1** | **0.513** | **0.592** | **2.1** |
| reflow student, 2 steps | 2 | 0.493 | 0.611 | 4.1 |
| reflow student, 4 steps | 4 | 0.480 | 0.644 | 8.2 |

- **Yes, and distillation also improves fidelity.** The 1-step reflow student is **11.5× faster** than the 4-step guided teacher. It does not lose emotion accuracy (0.51 vs 0.46, within noise), and it lands *closer* to the ground-truth latents (MSE 0.59 vs 0.72).
  - Naively cutting the teacher to one step breaks it: MSE 0.955, the worst of any sampler. Its emotion accuracy (0.53) does not show this. At n = 150 the classifier cannot separate the samplers (0.46–0.53), so latent MSE is the fidelity measure here.
  - The gain therefore comes from straightening the paths, not from using fewer steps alone.
  - Caveat: reflow trains toward the teacher's endpoint on straight paths, so a lower MSE partly reflects averaging. We have no sharpness or FVD metric to rule out mild blurring.
- **Real time.** At 2.1 ms per 320 ms window, the network part of the face runs about 150× faster than real time, with guidance on z baked in. In the demo, the whole face path (WavLM features, sampler, VAE decode and JPEG, on a shared GPU) renders 1.7 s of speech in about 0.2 s once warm (about 2 s on the first, cold call). The demo therefore defaults to the 1-step student; sampling steps are a toggle (1 / 2 / 4).
- **Evaluation history.** Two bugs were found and fixed; all rows above are from the third, corrected pass.
  - Pass 1 had a sampler bug: with audio guidance on, the s_z = 1 shortcut scaled the z term by s_a. It was fixed in `cfm_z.euler_sample_z`.
  - Pass 2 scored every model with C = 4 z, including the C = 16 face. It was fixed by giving each model its own encoder's z.
  - Neither fix changes a conclusion. Both earlier passes are kept in `runs/face/`.

### Voice: the weakest channel (no learned conditioning)

Kokoro has no z input, so the demo maps the agent's target emotion to a speaking rate and a style-vector blend toward a second Kokoro voice ([demo/affect.py](../demo/affect.py) `VOICE`). We synthesised the 12 CREMA-D sentences for each of the 6 targets, with the policy on and with it off ([bhaavsetu/eval/voice_policy.py](../bhaavsetu/eval/voice_policy.py), table in [voice_policy_table.md](../reports/results/voice_policy_table.md)).

| target | duration (s), off → on | median F0 (Hz), off → on | F0 spread (st), off → on |
|---|---|---|---|
| sad | 1.57 → **1.84** | 211 → **182** | 2.93 → 2.64 |
| happy | 1.57 → **1.43** | 211 → 206 | 2.93 → 2.67 |
| angry | 1.57 → 1.49 | 211 → 206 | 2.93 → **3.44** |
| fear | 1.57 → 1.57 | 211 → **191** | 2.93 → 2.57 |

- **The policy moves prosody in the expected direction** for sad (slower, lower pitch) and angry (wider pitch range).
- **q_φ cannot verify it.** We fed the agent's voice back through the same encoder that reads the user, closing the loop on one z space. q_φ labels *every* Kokoro utterance "angry", with or without the policy: P(target) is 0.167 off and 0.170 on, which is chance.
  - Synthetic speech is out of domain for an encoder trained on 73 CREMA-D actors.
  - So the voice channel carries z only through hand-set knobs, and our own metric cannot detect it. This is the strongest argument for the Phase-2 item: a TTS trained to take z directly (F5-TTS + LoRA, distilled with MeanFlow), with the read-back as its training-time consistency loss.

### Demo: the whole loop, live

`demo/server.py` (port 5004) runs the full cascade in one process, with the frozen Llama shared between the Ultravox and BhaavSetu modes:

  mic/VAD → Whisper + q_φ → LLM → Kokoro → avatar

- **Toggles:**
  - LLM mode: text-only / tag / bhaavsetu / ultravox;
  - avatar: TalkingHead 3-D / flowavatar;
  - agent policy: empathic / mirror;
  - face sampling steps.
- **Live readout:** the UI shows the affect reading (emotion bars and the KL of z in nats) and per-stage latency.
- **Defaults:** the C = 16 bridge, which has the highest held-out Î, and the 1-step reflow face. The face's z_agent comes from the q_φ the face was trained with (C = 4), so the bridge can be swapped independently.
- **"Same words, two moods":** a replay button plays a CREMA-D *test-speaker* clip of a chosen sentence and emotion. It uses the dataset transcript in place of ASR.
- **Disclosure: replay is curated.** It prefers clips that q_φ reads as the requested emotion: only 34 % (C = 4 encoder) to 39 % (C = 16) of test clips qualify, the same unseen-speaker accuracy as in RQ1. Without this, most replayed clips are misread, and the comparison shows nothing. The affect reading itself is still computed live, from the audio.

**End-to-end check** (`demo/e2e_test.py`). An angry and a happy test-speaker reading of *"That is exactly what happened"* go through the real WebSocket turn loop, with a fresh conversation per turn.

| mode | reply to the angry reading | reply to the happy reading |
|---|---|---|
| text-only | "Oh no, sounds like you're having a bit of déjà vu! …" | *identical* |
| tag | "Oh no, I'm so sorry to hear that. …" | "Oh, I'm so glad I was right! What's got you beaming like that?" |
| bhaavsetu (C = 16) | "I can tell you're really **frustrated** about this. …" | "I can tell you're really **upset** about this. …" |
| bhaavsetu (C = 4) | "I can tell you're really upset about this. …" | *identical* |
| ultravox | "I'm so glad I understood you correctly. …" | "I'm glad I was able to understand you correctly. …" |

- The required checks pass: text-only is identical across deliveries; q_φ reads both clips correctly; and in the expressive modes the voice and face policy changes (happy: Kokoro speed 1.06 and a style blend (up to 35 %, scaled by confidence) toward the af_bella voice, with a happy z_agent for the face).
- **On the reply, the demo reproduces the RQ2 finding rather than hiding it.**
  - The bridges respond with negative-valence empathy to the happy reading. C = 16 changes the wording, and C = 4 does not change it at all.
  - Only the explicit tag gets the valence right.
  - Ultravox, given the raw audio, changes wording but not stance.
- **Latency** (A6000, all models resident, about 23 GB):

| stage | measured |
|---|---|
| q_φ read (WavLM + encoder) | ≈ 50 ms (480 ms on the first, cold turn) |
| LLM time to first token | 100–110 ms (bhaavsetu), 190–280 ms (ultravox / tag), 280–550 ms (text) |
| Kokoro, first sentence | 0.86–1.9 s |
| flowavatar, first frame after its audio chunk | 77–170 ms (1 step) |

  Kokoro synthesis of the first sentence dominates the time to first audio. Streaming TTS is the obvious next optimisation.

---

## 4. Traceability to the proposal

The full table is in [PROBLEM_STATEMENT_v2.md §7](PROBLEM_STATEMENT_v2.md). In short:
- blocks 1–3 and every proposed evaluation (conflict set, preservation, speaker leakage, R–D) are delivered as proposed;
- block 4's flow-matching ℓ_style objective and few-step sampling are delivered on the **face** decoder instead of the TTS;
- block 5 (the animation extension) is promoted to core.

## 5. Limitations and Phase 2

**Limitations**
- **Acted, English, 12 sentences.** CREMA-D gives a clean conflict set, but its emotions are acted and exaggerated, and the sentences are lexically neutral by design. Two things remain untested: spontaneous affect, and texts whose words contradict the tone (sarcasm). The proposal's target users speak Indian English and Indic languages, which CREMA-D does not cover.
- **Teacher-bounded content.** g_ψ is trained to imitate a privileged teacher, the same frozen LLM told the true emotion. So the bridge can at best match `tag_oracle`, and "what an empathic reply is" is inherited from Llama-3.1-8B's prior, not learned from human preference data.
- **Judge-based content metrics.** Recoverability and appropriateness come from one LLM judge (Qwen2.5-7B) with no human ratings. The judge-free Î metric (§2.7) is the cross-check, but it is also model-based.
- **Speaker leakage is reduced, not removed.** z still identifies the test speaker about 3× above chance (§RQ1), so the privacy claim is a *rate* argument (a few nats cannot carry a voiceprint), not a guarantee.
- **The voice channel is not learned.** See the voice section above.
- **The face is a 64×64 mouth crop of one portrait identity**, scored by a classifier trained on CREMA-D crops. TalkingHead carries the full-face expression, but only through a hand-written mood mapping.
- **Seeds.** There are 3 seeds for stage 1 (at C = 2 and 8) and for the C = 4 bridge. Other bridge capacities, the contrastive bridge and all face models are single runs. The C = 4 seed spread is small on every metric except appropriateness on neutral items (±0.32). Differences on that column, including the contrastive bridge's, should not be over-read.

**Phase 2**
1. **A z-conditioned flow-matching TTS**, as in the original block 4: F5-TTS + LoRA on z, distilled to 1–2 steps with MeanFlow. Its training loss would include the q_φ read-back loss shown above.
2. **Expresso** (the Week-1 harness is ready) and an Indic emotional-speech corpus, for spontaneous and multilingual affect.
3. **Preference-tuning g_ψ** on human empathy ratings, instead of teacher imitation.
4. **On-device q_φ.** The encoder is 0.37 M parameters on top of WavLM-base-plus, so the "transcript + a few nats" edge split of [PRODUCT.md](PRODUCT.md) can be shipped.

## References

- Burgess et al., *Understanding disentangling in β-VAE*, 2018 (capacity-controlled objective).
- Alemi et al., *Deep Variational Information Bottleneck*, ICLR 2017.
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning*, EMNLP 2021.
- Vapnik & Vashist, *Learning using privileged information*, 2009.
- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023; Liu et al., *Rectified Flow*, ICLR 2023.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022.
- Peebles & Xie, *Scalable Diffusion Models with Transformers (DiT)*, ICCV 2023.
- Chen et al., *WavLM*, IEEE JSTSP 2022.
- Cao et al., *CREMA-D*, IEEE TAFFC 2014.
- Fixie.ai, *Ultravox*, 2024–25; Meta, *Llama 3.1*, 2024; Qwen team, *Qwen2.5*, 2024.
- Ganin & Lempitsky, *Unsupervised Domain Adaptation by Backpropagation* (GRL), ICML 2015.
