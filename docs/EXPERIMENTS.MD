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

