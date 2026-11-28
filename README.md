# BhaavSetu

**Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents**

**Gaurav** · Deep Generative Models Course Project

BhaavSetu (भाव-सेतु, "a bridge for feeling") is an emotion-aware voice agent with a talking avatar. A capacity-controlled β-VAE (`q_φ`) compresses *how* an utterance was spoken into a paralinguistic latent `z` of a few nats. The same `z` feeds downstream modules while keeping every large foundation backbone frozen and swappable:
- frozen Llama-3.1-8B-Instruct, through `k = 8` learned soft prompts (`g_ψ`);
- a `z`-conditioned flow-matching face generator (`c_ω(z)` + 1-step reflow distillation);
- a rule-based TTS voice policy (Kokoro-82M) and 3D avatar (TalkingHead).

| Document | Contents |
|---|---|
| **[docs/REPORT.md](docs/REPORT.md)** | Final course project report (motivation, goal evolution, method, RQ1–RQ4 results, figures, limitations) |
| **[submission/SHOWCASE.md](submission/SHOWCASE.md)** | Qualitative reply comparisons, latent visualizations, Kokoro audio samples, and 12 recorded demo turns |
| [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md) | Short record of the goal changes and scope decisions |
| [PROBLEM_STATEMENT.MD](PROBLEM_STATEMENT.MD), [docs/PROBLEM_STATEMENT_v2.md](docs/PROBLEM_STATEMENT_v2.md) | Original proposal and revised project scope |
| [docs/EXPERIMENTS.MD](docs/EXPERIMENTS.MD), [docs/NOTES.md](docs/NOTES.md) | Experiment log and working implementation notes |

```
mic ─► VAD ─┬─► Whisper ASR ─► transcript t ─────────────────────────────────┐
            └─► WavLM-base+ ─► q_φ (β-VAE, capacity C nats) ─► z_user ──► g_ψ ─► 8 soft tokens
                                    │                                         ▼
                                    │                          frozen Llama-3.1-8B-Instruct ─► reply
                                    └─► p(e|z) ─► policy ─► z_agent ─┬─► Kokoro TTS (rate + style blend)
                                                                     ├─► TalkingHead 3-D (mood)
                                                                     └─► flow-matching face (CFM-DiT + c_ω(z))
```

## Project Scope & Goal Evolution

This repository reflects the progression from the original proposal to the final CREMA-D + FlowAvatar system. The concise history is in [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md):
- **CREMA-D as conflict set:** Replaced Expresso for main training/evaluation so that 12 fixed neutral sentences spoken across 6 emotions directly isolate delivery from words.
- **Controlled LLM comparison:** Used frozen Llama-3.1-8B-Instruct (matching Ultravox v0.6's backbone) in place of Qwen3-1.7B.
- **Flow matching on the face decoder:** Moved the `ℓ_style` conditional flow-matching and 1-step distillation study from F5-TTS (~100 GPU-hours) to the 14.3 M talking-face DiT (`third_party/flowavatar/`), while Kokoro TTS uses an explicit `z`-driven prosody policy.

## Summary of Results (Unseen CREMA-D Test Speakers)

- **RQ1 (Rate–distortion and speaker leakage):** 0.51 nats of `z` already matches a 74-d prosody vector for linear emotion decoding (0.481 vs. 0.463, chance 0.171), rising to 0.560 at `C = 16`. Conditioning the VAE decoder on a neutral same-speaker reference keeps most identity out of `z` (removing it triples the same-speaker cosine gap from 0.07 to 0.24).
- **RQ2 (Present vs. used):** Ultravox's LLM-space audio tokens linearly encode emotion at 0.539 accuracy, yet its replies on the conflict set remain at chance recoverability (0.160 vs. 0.167 for `text_only`). Injecting `z` via `g_ψ` raises distinct-reply rate to 0.60–0.66 and appropriateness to 4.04 ± 0.03 (vs. 3.64 text-only), though largely through generic empathy.
- **RQ3 (Per-consumer budget):** Using a judge-free likelihood bound `Î`, the frozen LLM reflects 0.14–0.27 nats of delivery (0.46 with prototype `z`, vs. 1.49 teacher). The flow-matching face uses ~0 nats because its driving audio input already carries delivery.
- **RQ4 (Real-time sampling):** 1-step online reflow distillation runs 11.5× faster than the 4-step guided teacher (2.1 ms vs. 24.3 ms per 320 ms window) with no accuracy drop (0.513 vs. 0.460) and lower latent MSE (0.592 vs. 0.722).

![Present vs. used](submission/media/figures/present_vs_used.png)

See [submission/SHOWCASE.md](submission/SHOWCASE.md) for reply comparisons, voice policy audio clips, and 12 recorded demo turn videos.

## Repository Map

```
bhaavsetu/
  data/        cremad.py (feature/target tensors), posteriors.py (cached q_φ posteriors, z prototypes)
  features/    wavlm.py (layers 3/6/9/12), prosody.py (74-d F0/energy stats + contours)
  models/      para_encoder.py (q_φ β-VAE / VIB, speaker-ref decoder, GRL adversary)
               soft_prompt.py  (g_ψ: z -> k soft tokens spliced into a frozen Llama)
  face/        cfm_z.py (flowavatar CFM-DiT + zero-init c_ω(z), CFG on z, Euler sampler)
  train/       stage1_vae.py, stage2_softprompt.py, stage3_face.py, stage3_reflow.py
  llm/         prompts.py (persona, teacher, ambiguous text pool), model.py (Llama helpers)
  eval/        rd_curve.py (RQ1), conflict.py (RQ2/3-LLM), llm_ce.py (judge-free Î), face.py (RQ3/RQ4),
               voice_policy.py, + Week-1 harness (wer, utmos, sim, emotion, prosody)
scripts/       cremad_manifest.py, precompute_cremad.py, sweep_capacity.py, probe_ultravox.py,
               gen_teacher_replies.py, face_encode_shards.py, export_results.py, make_showcase.py
demo/          server.py (live app), affect.py, face_worker.py, voice.py, static/ (UI + TalkingHead)
submission/    SHOWCASE.md + media/ (11 figures, 6 voice samples, 12 turn videos)
reports/       committed evaluation tables (results/) and figures (figures/)
docs/          REPORT.md, PROJECT_HISTORY.md, PROBLEM_STATEMENT_v2.md, EXPERIMENTS.MD, NOTES.md, LICENSES.md
third_party/   flowavatar/ (vendored flow-matching avatar model code)
tests/         unit tests (KL vs. Monte Carlo, one-batch overfit, zero-init equivalences)
```

## Setup & Reproduction

Experiments ran on a single NVIDIA A6000 (48 GB) with Python 3.10, PyTorch 2.7.1 (CUDA 11.8), and `transformers 4.51.3` ([requirements.txt](requirements.txt)). External weights and assets default to sibling directories via environment variables (`FLOWAVATAR_ROOT`, `LLAMA_DIR`, `ULTRAVOX_DIR`, `WHISPER_DIR`, `WAVLM_DIR`), and CREMA-D audio is expected under `data/raw/cremad/AudioWAV/`. Trained checkpoints (`runs/`) and raw/cached audio are not committed due to size; exported tables and media are committed in `reports/` and `submission/media/`.

```bash
# 1. Data + features (~20 min)
python scripts/cremad_manifest.py
python scripts/precompute_cremad.py

# 2. RQ1: capacity sweep (~1 min per run) and R–D evaluation
python scripts/sweep_capacity.py
python -m bhaavsetu.eval.rd_curve

# 3. RQ2: probe Ultravox audio tokens
python scripts/probe_ultravox.py

# 4. RQ2 / RQ3-LLM: teacher dialogues, g_ψ bridges, conflict set, and judge-free Î
python scripts/gen_teacher_replies.py --split train
for C in 1 4 16; do python -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C$C/ckpt.pt --name gpsi_vib_C$C; done
python -m bhaavsetu.eval.conflict generate --ultravox --tag-vae runs/vae/vib_C4/ckpt.pt
python -m bhaavsetu.eval.conflict judge && python -m bhaavsetu.eval.conflict report
python scripts/gen_teacher_replies.py --split heldout --samples 2
python -m bhaavsetu.eval.llm_ce --bridges runs/stage2/gpsi_vib_C{1,4,16}/gpsi.pt

# 5. RQ3-face / RQ4: z-conditioned flow-matching face and 1-step reflow
python scripts/face_encode_shards.py
python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --name face_vib_C4
python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C16/ckpt.pt --name face_vib_C16
python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --name face_noz --no-z
python -m bhaavsetu.train.stage3_reflow --teacher runs/face/face_vib_C4/ckpt.pt --name face_vib_C4_reflow --steps 2000
python -m bhaavsetu.eval.face --models runs/face/*/ckpt.pt

# 6. Voice policy, result export, showcase media, and unit tests
python -m bhaavsetu.eval.voice_policy --device cpu
python scripts/export_results.py
python scripts/make_showcase.py figures
python -m pytest tests -q
```

## Live Demo

```bash
CUDA_VISIBLE_DEVICES=0 python demo/server.py          # http://localhost:5004 (~23 GB VRAM)
DEMO_LLM=0 python demo/smoke_test.py                  # No-LLM check of WebSocket, affect, TTS, and face
CUDA_VISIBLE_DEVICES=0 python demo/e2e_test.py        # Angry vs. happy turns across all LLM modes
```

The browser UI toggles LLM mode (`ultravox`, `text`, `tag`, `bhaavsetu` on the same frozen Llama weights), avatar backend (`TalkingHead 3-D` or `FlowAvatar` at 1/2/4 steps), agent policy (`empathic` or `mirror`), persona (`home companion` or `customer support`), and live microphone or held-out CREMA-D clip replay (sampling clips correctly classified by `q_φ`; see [docs/REPORT.md](docs/REPORT.md)).

## Provenance and Licenses

- `third_party/flowavatar/` and its base face checkpoints are vendored from the author's earlier flow-matching avatar work (see `third_party/flowavatar/NOTICE.md`).
- Dataset, model, and client library licenses are listed in [docs/LICENSES.md](docs/LICENSES.md).
