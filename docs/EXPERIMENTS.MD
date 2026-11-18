# Experiment log

Every run is listed here, including negative and aborted ones. Numbers are on the speaker-disjoint **test** split (9 unseen CREMA-D actors) unless noted. Tables regenerate with the commands in the [README](../README.md); copies are kept under [reports/results/](../reports/results/).

## E0. Week 1 (Expresso, preliminary)

Expresso manifests, feature caches (mel24, WavLM-large L12, Whisper encoder, ASR) and the evaluation harness (WER, UTMOS, SIM, emotion2vec+, F0/energy DTW), with a ground-truth run. See [Week1.MD](Week1.MD) and [NOTES.md](NOTES.md). The Expresso audio and caches live on a different machine, so v2 moved to CREMA-D (see PROBLEM_STATEMENT_v2 §5).

## E1. q_φ capacity sweep (RQ1)

`scripts/sweep_capacity.py`: 4,000 steps, batch 64, lr 1e-3, β = 50, d = 16, about 1 minute per run. KL meets its target C to within 0.01 nats in every run.

| run | C | rate (nats) | active dims | prosody MSE ↓ | emotion probe ↑ | emotion head | speaker-ID ↓ | emo cos-gap ↑ | spk cos-gap ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ref_wavlm_L9 | – | – | – | – | 0.630 | – | 0.810 | 0.109 | 0.094 |
| ref_prosody | – | – | – | – | 0.463 | – | 0.389 | 0.153 | 0.219 |
| text_only | 0.0 | 0.00 | – | – | 0.171 | – | 0.111 | 0.000 | 0.000 |
| unsup_C0.5 | 0.5 | 0.51 | 1 | 0.535 | 0.459 | – | 0.366 | 0.426 | 0.091 |
| unsup_C1 | 1.0 | 1.01 | 1 | 0.513 | 0.462 | – | 0.356 | 0.439 | 0.082 |
| unsup_C2 | 2.0 | 2.00 | 1 | 0.504 | 0.463 | – | 0.278 | 0.422 | 0.072 |
| unsup_C4 | 4.0 | 4.00 | 1 | 0.514 | 0.484 | – | 0.375 | 0.412 | 0.068 |
| unsup_C8 | 8.0 | 8.00 | 3 | 0.520 | 0.501 | – | 0.468 | 0.408 | 0.072 |
| unsup_C16 | 16.0 | 16.00 | 4 | 0.477 | 0.539 | – | 0.356 | 0.363 | 0.107 |
| unsup_C32 | 32.0 | 32.00 | 8 | 0.487 | 0.534 | – | 0.477 | 0.362 | 0.099 |
| vib_C0.5 | 0.5 | 0.51 | 2 | 0.551 | 0.481 | 0.364 | 0.301 | 0.442 | 0.086 |
| vib_C1 | 1.0 | 1.01 | 2 | 0.513 | 0.466 | 0.366 | 0.324 | 0.458 | 0.077 |
| vib_C2 | 2.0 | 2.00 | 1 | 0.509 | 0.459 | 0.348 | 0.306 | 0.420 | 0.071 |
| vib_C4 | 4.0 | 4.00 | 1 | 0.516 | 0.484 | 0.347 | 0.417 | 0.423 | 0.070 |
| vib_C8 | 8.0 | 8.00 | 2 | 0.523 | 0.492 | 0.358 | 0.389 | 0.425 | 0.058 |
| vib_C16 | 16.0 | 16.00 | 6 | 0.482 | 0.560 | 0.393 | 0.361 | 0.369 | 0.110 |
| vib_C32 | 32.0 | 32.01 | 7 | 0.499 | 0.561 | 0.431 | 0.449 | 0.379 | 0.103 |
| nos_C4 | 4.0 | 4.00 | 2 | 0.429 | 0.492 | – | 0.426 | 0.290 | 0.235 |
| nos_C16 | 16.0 | 16.00 | 5 | 0.332 | 0.519 | – | 0.523 | 0.212 | 0.239 |
| adv_C4 | 4.0 | 4.00 | 1 | 0.518 | 0.474 | – | 0.384 | 0.406 | 0.071 |
| adv_C16 | 16.0 | 16.00 | 4 | 0.475 | 0.538 | – | 0.394 | 0.357 | 0.110 |

| family | C | n seeds | emotion probe (mean ± std) | speaker-ID (mean ± std) |
|---|---:|---:|---:|---:|
| unsup | 2.0 | 3 | 0.483 ± 0.014 | 0.323 ± 0.032 |
| unsup | 8.0 | 3 | 0.484 ± 0.016 | 0.406 ± 0.044 |
| vib | 2.0 | 3 | 0.482 ± 0.016 | 0.392 ± 0.062 |
| vib | 8.0 | 3 | 0.519 ± 0.020 | 0.380 ± 0.016 |

The `nos` and `adv` rows are the ablations: no speaker reference, and a gradient-reversal speaker adversary. The `_s1` / `_s2` seeds are aggregated in the second table. The sweep was paused once, to free the GPU for reflow, and resumed with `--skip-done`.

Reference rows: raw pooled WavLM-L9 (768-d) emo 0.630 / spk 0.810; the 74-d prosody vector emo 0.463 / spk 0.389; chance 0.171 / 0.111. The Ultravox probe (E2) gives emo 0.648 (audio tower) and 0.539 (LLM-space tokens).

Observations:
- **Half a nat already carries most of the decodable emotion.** At 0.5 nats a linear probe reaches 0.46–0.48, the same as the full 74-d prosody vector. It then climbs slowly to 0.56 at 16–32 nats, against a ceiling of 0.63 for raw WavLM. With 1–2 active dimensions, the first nat is mostly an arousal axis.
- **Speaker leakage is far below the raw features** (0.28–0.47 against 0.81 for WavLM-L9) but is not at chance (0.11). It is lowest at C ≤ 2 nats.
- The VIB term (λ = 1) barely changes the probe accuracy. Its own linear head scores lower (0.35–0.43) than a post-hoc probe on μ, because the head was trained on noisy z samples.
- The distortion (prosody MSE) falls overall, from 0.55 to 0.48, but is noisy between 4 and 8 nats, where the extra rate goes into the WavLM block of x.

## E2. Ultravox audio-embedding probe (RQ2, "present")

`scripts/probe_ultravox.py`: mean-pooled Ultravox v0.6 audio-tower output and projector output for all 7,442 clips, with a logistic-regression probe (train speakers → test speakers).

| feature | dim | emo acc | macro-F1 |
|---|---:|---:|---:|
| audio tower (fine-tuned Whisper-turbo encoder) | 1280 | 0.648 | 0.649 |
| projector output (soft tokens the LLM actually sees) | 4096 | 0.539 | 0.540 |

The emotion information is linearly present in the very tokens Llama receives, at about the level of a 16-nat z.

## E3. Teacher dialogues

`scripts/gen_teacher_replies.py --split train`: 89 texts × 6 emotions × 3 samples = 1,602 replies (temperature 0.8), in 210 s.

- **v1 aborted**: the replies contained stage directions (`*concerned expression*`, `(laughs)`). We added a "no stage directions" instruction and a regex strip, then regenerated; 0 stage directions remain.

## E4. g_ψ soft prompts (RQ2/RQ3-LLM)

- **Aborted run**: the first launch hit an out-of-memory error at step ~40, because it shared the GPU with the VAE sweep and face training. We paused the sweep and relaunched.

`python -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C{1,4,16}/ckpt.pt`: 600 steps, batch 16, lr 3e-4 (one-cycle), k = 8 soft tokens, frozen Llama-3.1-8B-Instruct in bf16 with gradient checkpointing. Each run takes 19 min and peaks at about 35 GB.

| bridge | final train CE | Î held-out, 4 clips (nats) | Î, prototype z | 6-way acc | NLL gain vs anchor-only |
|---|---:|---:|---:|---:|---:|
| gpsi_vib_C1 | 0.554 | 0.135 ± 0.036 | 0.161 | 0.351 | 10.1 |
| gpsi_vib_C4 | 0.553 | 0.171 ± 0.035 | 0.197 | 0.344 | 9.7 |
| gpsi_vib_C16 | 0.547 | 0.271 ± 0.050 | 0.460 | 0.428 | 10.5 |
| teacher (tag oracle) | — | 1.485 ± 0.029 | — | 0.888 | — |

The held-out set is `scripts/gen_teacher_replies.py --split heldout --samples 2`: 23 texts × 6 emotions × 2 samples = 276 replies, made of the 20 held-out texts plus the 3 held-out CREMA-D sentences. Run with `python -m bhaavsetu.eval.llm_ce`.

- **v1 of the metric was a negative result.** With one clip per emotion, the plug-in Î came out at −0.13 / −0.20 / −0.18 nats, even though accuracy was above chance. The log-mean-exp is dominated by the luckiest of six heavy-tailed sequence likelihoods. Marginalising z over 4 clips fixes it; the v1 numbers are kept in `runs/llm_ce/summary_v1_one_clip.json`.
- The training CE barely depends on C, so CE alone does not show how much of z the bridge uses. Î does.

**Seeds and contrastive variant (C = 4).** All runs use `--vae runs/vae/vib_C4/ckpt.pt`.

| run | command flags | wall time | Î held-out (nats) | 6-way acc | matched NLL |
|---|---|---:|---:|---:|---:|
| gpsi_vib_C4 (seed 0) | defaults (bs 16, 600 steps) | 19 min (shared GPU) | 0.171 ± 0.035 | 0.344 | 18.05 |
| gpsi_vib_C4_s1 | `--seed 1` | 10 min | 0.167 ± 0.037 | 0.337 | — |
| gpsi_vib_C4_s2 | `--seed 2` | 10 min | 0.164 ± 0.041 | 0.326 | — |
| gpsi_vib_C4_nce | `--contrast 2 --bs 5 --steps 1200` (λ = 0.1) | 31 min | 0.079 ± 0.030 | 0.275 | 18.79 |
| gpsi_vib_C4_bs5 (control) | `--bs 5 --steps 1200` | 6.5 min | 0.116 ± 0.039 | 0.304 | 17.76 |

The seeds and the contrastive run were also judged on the conflict set: `conflict generate --append`, then `judge` and `report`. Their rows are in [conflict_table.md](../reports/results/conflict_table.md).

- **Seeds.** The 3-seed mean is recoverability 0.199 ± 0.013, appropriateness 4.04 ± 0.03, approp. on neutral 3.83 ± 0.32, distinct 0.60 ± 0.01.
- **Contrastive: negative result.**
  - The InfoNCE term stayed near chance for all 1,200 steps (0.8–1.3 against log 3 ≈ 1.10).
  - Under the judge it scores recoverability 0.191, appropriateness 4.05, approp. on neutral 4.19, distinct 0.54.
  - The first comparison, against the batch-16 bridge, made it look much worse (Î 0.079 vs 0.171). That was confounded: batch 5 was the most that fit with 3× the sequences.
  - The batch-5 CE control accounts for most of the gap (0.116). The remaining −0.04 nats from InfoNCE is within one standard error.
- **Queue incident.** The seed runs waited behind a GPU gate that checks `pgrep -f` for running eval processes. A follow-up waiter's own command line contained `bhaavsetu.eval.llm_ce`, so the gate never opened, even with the GPU idle. Moving the waiter into a script file fixed it; about 3 min of GPU time was lost.

## E5. Conflict-set evaluation

`python -m bhaavsetu.eval.conflict generate --ultravox && ... judge && ... report`. The 282 items are 162 from set A (real test-actor audio of TIE / IWW / ITH, all emotions and intensities) and 120 from set B (held-out texts with test-actor z). Generation is greedy; the judge is Qwen2.5-7B-Instruct. Generation takes about 60 min for all systems including Ultravox, and judging about 5 min.

| system | recov ↑ | approp ↑ | approp (neutral) | distinct ↑ |
|---|---:|---:|---:|---:|
| text_only | 0.167 | 3.64 | 4.70 | 0.17 |
| ultravox (set A) | 0.160 | 3.62 | 4.70 | 0.48 |
| tag_pred | 0.216 | 4.18 | 3.57 | 0.61 |
| bhaavsetu@C1 | 0.174 | 4.01 | 3.85 | 0.64 |
| bhaavsetu@C4 | 0.206 | 4.02 | 3.49 | 0.60 |
| bhaavsetu@C16 | 0.177 | 4.13 | 3.81 | 0.66 |
| tag_oracle | 0.333 | 4.61 | 4.21 | 0.96 |

- The judge's recoverability ceiling is low: 0.33 even for the teacher. Short empathic replies rarely name the emotion they respond to.
- Ultravox's replies vary across deliveries (0.48) without tracking them: its recoverability is at chance. That variation probably comes from small transcription and wording differences in its own audio understanding.
- The emotion-head accuracy behind tag_pred is 0.340 on set A.
- Qualitatively, the bridges give a "generic empathy" shift (*"I'm so sorry to hear that…"*) for every z. Examples are in [conflict_examples.md](../reports/results/conflict_examples.md).

## E6. z-conditioned face (RQ3-face, RQ4)

**Data.** `scripts/face_encode_shards.py` encodes the flowavatar CREMA-D video shards with the frozen face VAE: 6,707 train clips (437k frames) and 728 val clips (47k frames). The split follows flowavatar's split.

**Fine-tunes.** Each run starts from flowavatar's `checkpoints/cfm/best.pt`: `python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C{4,16}/ckpt.pt --name face_vib_C{4,16}`, plus a `--no-z` control. Settings: 8,000 steps, batch 64, lr 5e-5 for the DiT and 5e-4 for c_ω, z-dropout 0.1.

| run | final velocity loss | wall time |
|---|---:|---:|
| face_noz (z always dropped) | 0.4542 | 99 min |
| face_vib_C4 | 0.4525 | 68 min |
| face_vib_C16 | 0.4523 | 57 min |

Wall time varies because the GPU was shared with the VAE sweep and stage 2.

- **C = 1 was skipped.** After the C = 4 / C = 16 null result there was nothing to resolve at lower capacity, and the GPU time went to stage-2 seeds.

**Reflow (RQ4).** `python -m bhaavsetu.train.stage3_reflow --teacher runs/face/face_vib_C4/ckpt.pt --name face_vib_C4_reflow --steps 2000`:
- teacher: 4 Euler steps with CFG s_a = 2, s_z = 1.5;
- batch 64, lr 2e-5;
- loss 0.134 → 0.069 over 98 min;
- 2,000 steps instead of the default 3,000, for time.

The first launch ran out of memory while sharing the GPU with the sweep, conflict generation and face_noz. It was relaunched alone.

**Evaluation.** `python -m bhaavsetu.eval.face` runs on 150 val clips:
- a latent emotion classifier trained on ground-truth latents (0.805 on held-out ground truth);
- the swapped-z prototype test (follow-z);
- latent MSE;
- CUDA-synchronised ms per 8-frame window.

The rows are in [face_summary.csv](../reports/results/face_summary.csv), and the tables are in REPORT RQ3 and RQ4.

- **v1 had a sampler bug.** With audio guidance on, the s_z = 1 shortcut (reuse the full pass as the no-z pass) scaled the z term by s_a. It was fixed in `cfm_z.euler_sample_z` (the shortcut now needs s_z = s_audio = 1), and everything was re-evaluated.
  - v1 is kept in `runs/face/summary_v1_shortcut_bug.csv`.
  - v1 timings are also inflated, because the GPU was shared.
- **v2 scored every model in the first model's z space.** The default `--vae` was taken from `paths[0]` (face_noz, C = 4), so face_vib_C16 was evaluated with C = 4 z and prototypes. It was fixed: each model now uses `ck["vae"]` (`python -m bhaavsetu.eval.face`, v3, 25 min). v2 is kept in `runs/face/summary_v2_shared_z.csv`.
  - With its own z, C = 16 moves to 0.48 / 0.50 / 0.49 at s_z = 1 / 2 / 3, and follow-z rises to 0.19 at s_z = 3.
  - **The C = 4 rows also moved, by up to 0.06** (e.g. 1 step: 0.493 → 0.527), although their z is unchanged. That is the run-to-run noise of the evaluation, which retrains the latent classifier, on top of ±0.04 binomial noise. The C = 16 changes are inside it.
- **Outcome: null for RQ3-face, positive for RQ4.**
  - Every guided z-model is within the evaluation noise of the no-z control on emotion accuracy (0.46–0.50 vs 0.47), and follow-z is 0.11–0.15. The exception is 0.19 for C = 16 at s_z = 3, a single-run hint.
  - The 1-step reflow student matches the 4-step teacher's accuracy (0.51 vs 0.46), with lower latent MSE (0.59 vs 0.72), at 2.1 vs 24.3 ms/window.
  - The interpretation (z is redundant with the driving audio) is in REPORT RQ3.

## E7. Voice policy check

`python -m bhaavsetu.eval.voice_policy --device cpu`: 12 sentences × 6 target emotions, policy on vs off, about 3 min on CPU. The full table is in [voice_policy_table.md](../reports/results/voice_policy_table.md).

The policy shifts prosody in the intended direction:
- sad: 1.57 → 1.84 s, median F0 211 → 182 Hz;
- happy: 1.43 s;
- angry: F0 spread 2.93 → 3.44 st.

But q_φ's own read-back of the agent's voice is at chance with the policy both on and off (P(target) 0.167 / 0.170). q_φ reads every Kokoro utterance as "angry": synthetic speech is out of domain for an encoder trained on CREMA-D actors.

This is a negative result, and it is recorded as the motivation for a learned z-TTS (Phase 2).

- `pyworld` / `funasr` are not installed in the env, so this run uses librosa pYIN rather than the Week-1 harness judges.

## E8. Demo checks

**Smoke test, without the LLM** (`DEMO_LLM=0 python demo/smoke_test.py`). It checks:
- the WS handshake and settings;
- a replayed clip yields an affect reading and a transcript;
- Kokoro synthesises under all 6 voice policies (0.66–1.3 s per sentence);
- the 1-step reflow face renders 42 frames in about 0.2 s once warm (about 2 s on the first, cold call);
- happy and sad z_agent give different faces (mean pixel difference 2.8).

It passes.

**End-to-end, with the LLM** (`python demo/e2e_test.py`, about 23 GB GPU, about 1 min after load). Every mode gets an angry and a happy reading of TIE from a test speaker; results are written to `runs/demo/e2e.json`.
- **Run 1 (16:23) exposed two demo bugs.**
  - Stage directions (`(laughs)`, `*nods*`) reached the displayed text and the history. TTS already stripped them. Fix: reuse the eval's `strip_stage_directions` at turn end.
  - The random replay clip for "happy" was read by q_φ as sad, so the bhaavsetu replies were identical for an uninteresting reason. Fix: replay prefers clips that q_φ reads correctly. This is disclosed in REPORT, Demo.
- **Run 2 (17:08), C = 4 bridge.** Both clips are read correctly and text-only is identical, so the test passes. The bhaavsetu replies are still identical ("I can tell you're really upset…"). Kept as `runs/demo/e2e_gpsi_C4.json`.
- **Run 3, C = 16 bridge** (`BHAAVSETU_GPSI=runs/stage2/gpsi_vib_C16/gpsi.pt`). The replies differ, but only in wording ("frustrated" vs "upset"); both are negative-valence for the happy reading. Kept as `runs/demo/e2e_gpsi_C16.json`.
  - The demo default was switched to C = 16 because it has the highest held-out Î, not because of this example.
  - The face now takes z_agent from its own training encoder (C = 4), so changing the bridge does not change the face's z space.
- **Latency** (run 3): q_φ about 50 ms; LLM first token 100–460 ms; Kokoro first sentence 0.86–1.7 s; flowavatar first frame 77–170 ms after its audio chunk.
