# Experiment Log

All reported metrics below are evaluated on the speaker-disjoint **test** split (9 unseen CREMA-D actors) unless noted otherwise. Reproduction commands are listed in [README.md](../README.md), and exported tables are committed under [reports/results/](../reports/results/).

## E0. Preliminary Expresso Setup and Harness

Manifests (`data/manifests/expresso_read_*.jsonl`) and the five-metric evaluation harness (`bhaavsetu/eval/`: WER, UTMOS, speaker similarity, emotion2vec+, F0/energy DTW) were built and benchmarked on the ground-truth Expresso `read` test split (`runs/eval/gt/expresso_read_test/summary.md`). Subsequent v2 experiments moved to CREMA-D for its parallel neutral-text structure (see [PROBLEM_STATEMENT_v2.md §5](PROBLEM_STATEMENT_v2.md)).

## E1. `q_φ` Capacity Sweep (RQ1)

`scripts/sweep_capacity.py`: 4,000 steps, batch 64, lr `1e-3`, `β = 50`, `d = 16`, ~1 minute per run. KL converges to within 0.01 nats of `C` in every run.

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

Key observations:
- At 0.5 nats (`1–2` active dimensions), linear emotion probe accuracy reaches 0.46–0.48 (matching the 74-d prosody vector at 0.463) and plateaus at 0.56 at `C = 16–32` nats (raw WavLM-L9: 0.630).
- Speaker-ID accuracy from `z` (0.28–0.47) stays well below raw WavLM-L9 (0.810) when speaker reference `s` is present; removing `s` (`nos`) causes the same-speaker cosine gap to rise from 0.07–0.11 to 0.24.
- Adding VIB (`λ = 1`) or the GRL speaker adversary (`adv`) leaves probe accuracy largely unchanged; the built-in VIB head scores lower (0.35–0.43) than post-hoc probing on `μ` because it trains on noisy sampled `z`.

## E2. Ultravox Audio-Embedding Probe (RQ2)

`scripts/probe_ultravox.py`: mean-pooled Ultravox v0.6 audio-tower output and projector output evaluated with logistic regression across the speaker-disjoint split ([ultravox_probe.json](../reports/results/ultravox_probe.json)).

| feature | dim | emo acc | macro-F1 |
|---|---:|---:|---:|
| audio tower (Whisper-turbo encoder) | 1280 | 0.648 | 0.649 |
| projector output (LLM input tokens) | 4096 | 0.539 | 0.540 |

## E3. Teacher Dialogues and `g_ψ` Soft Prompts (RQ2 / RQ3-LLM)

`scripts/gen_teacher_replies.py --split train`: 89 texts × 6 emotions × 3 samples = 1,602 replies (`data/stage2/teacher_train.jsonl`, temperature 0.8, stage directions stripped). Held-out evaluation uses 23 texts × 6 emotions × 2 samples = 276 replies (`data/stage2/teacher_heldout.jsonl`).

`python -m bhaavsetu.train.stage2_softprompt`: 600 steps, batch 16, lr `3e-4` (one-cycle), `k = 8` soft tokens, frozen Llama-3.1-8B-Instruct in bf16 with gradient checkpointing (~19 min, ~35 GB peak VRAM).

| bridge | final train CE | `Î` held-out, 4 clips (nats) | `Î`, prototype `z` | 6-way acc | NLL gain vs. anchor |
|---|---:|---:|---:|---:|---:|
| `gpsi_vib_C1` | 0.554 | 0.135 ± 0.036 | 0.161 | 0.351 | 10.1 |
| `gpsi_vib_C4` | 0.553 | 0.171 ± 0.035 | 0.197 | 0.344 | 9.7 |
| `gpsi_vib_C16` | 0.547 | 0.271 ± 0.050 | 0.460 | 0.428 | 10.5 |
| teacher (tag oracle) | — | 1.485 ± 0.029 | — | 0.888 | — |

**`C = 4` seeds and contrastive variant:**

| run | flags | wall time | `Î` held-out (nats) | 6-way acc | matched NLL |
|---|---|---:|---:|---:|---:|
| `gpsi_vib_C4` (seed 0) | defaults (bs 16, 600 steps) | 19 min | 0.171 ± 0.035 | 0.344 | 18.05 |
| `gpsi_vib_C4_s1` | `--seed 1` | 10 min | 0.167 ± 0.037 | 0.337 | 18.20 |
| `gpsi_vib_C4_s2` | `--seed 2` | 10 min | 0.164 ± 0.041 | 0.326 | 17.70 |
| `gpsi_vib_C4_nce` | `--contrast 2 --bs 5 --steps 1200` (`λ = 0.1`) | 31 min | 0.079 ± 0.030 | 0.275 | 18.79 |
| `gpsi_vib_C4_bs5` (control) | `--bs 5 --steps 1200` | 6.5 min | 0.116 ± 0.039 | 0.304 | 17.76 |

The InfoNCE loss remained near chance (`log 3 ≈ 1.10`) throughout training; reducing batch size from 16 to 5 accounts for most of the `Î` drop relative to the default `C = 4` run.

## E4. Conflict-Set Evaluation

`python -m bhaavsetu.eval.conflict`: 282 items (162 Set A real test-actor audio on TIE / IWW / ITH; 120 Set B held-out texts with test-actor `z`), greedy decoding, Qwen2.5-7B-Instruct judge ([conflict_table.md](../reports/results/conflict_table.md)).

| system | recov ↑ | approp ↑ | approp (neutral) | distinct ↑ |
|---|---:|---:|---:|---:|
| `text_only` | 0.167 | 3.64 | 4.70 | 0.17 |
| `ultravox` (Set A) | 0.160 | 3.62 | 4.70 | 0.48 |
| `tag_pred` | 0.216 | 4.18 | 3.57 | 0.61 |
| `bhaavsetu@C1` | 0.174 | 4.01 | 3.85 | 0.64 |
| `bhaavsetu@C4` (3 seeds) | 0.199 ± 0.013 | 4.04 ± 0.03 | 3.83 ± 0.32 | 0.60 ± 0.01 |
| `bhaavsetu@C16` | 0.177 | 4.13 | 3.81 | 0.66 |
| `bhaavsetu@C4_nce` | 0.191 | 4.05 | 4.19 | 0.54 |
| `tag_oracle` | 0.333 | 4.61 | 4.21 | 0.96 |

The emotion-head accuracy behind `tag_pred` is `0.340` on Set A. Examples are exported in [conflict_examples.md](../reports/results/conflict_examples.md) and [showcase_examples.md](../reports/results/showcase_examples.md).

## E5. `z`-Conditioned Face and Reflow Distillation (RQ3-face, RQ4)

`scripts/face_encode_shards.py` encodes CREMA-D mouth-crop video shards (6,707 train clips, 728 val clips). Each Stage 3 run fine-tunes from flowavatar's base CFM-DiT checkpoint for 8,000 steps (batch 64, lr `5e-5` DiT / `5e-4` `c_ω`, `z`-dropout 0.1):

| run | final velocity loss | wall time |
|---|---:|---:|
| `face_noz` (`z` always dropped) | 0.4542 | 99 min |
| `face_vib_C4` | 0.4525 | 68 min |
| `face_vib_C16` | 0.4523 | 57 min |

Online reflow (`bhaavsetu.train.stage3_reflow`, 2,000 steps, batch 64, lr `2e-5`, teacher 4 steps with CFG `s_a = 2, s_z = 1.5`) reduces regression loss from `0.134` to `0.069` in 98 min. Evaluation on 150 validation clips (`bhaavsetu.eval.face`, latent classifier ceiling `0.804` on 728 ground-truth clips) is committed in [face_summary.csv](../reports/results/face_summary.csv); see [REPORT.md §3.3–3.4](REPORT.md) for full tables.

## E6. Voice Policy and Live Demo Checks

- **Voice policy (`bhaavsetu.eval.voice_policy --device cpu`):** Shifts duration and F0 across 12 CREMA-D sentences × 6 targets ([voice_policy_table.md](../reports/results/voice_policy_table.md)), while `q_φ` read-back remains at chance (P(target) `0.167` off vs. `0.170` on).
- **Demo tests (`demo/smoke_test.py`, `demo/e2e_test.py`):** Verified WebSocket turn loop, live affect/rate readout, Kokoro synthesis across all 6 policies, 1-step reflow rendering, and angry vs. happy turn comparison across all four LLM modes (stage latencies summarized in [REPORT.md §3.5](REPORT.md) and [submission/media/turns/turns.json](../submission/media/turns/turns.json)).
