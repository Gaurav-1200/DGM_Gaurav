# BhaavSetu

**Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents**

BhaavSetu (भाव-सेतु, "a bridge for feeling") is an emotion-aware voice agent with a talking avatar.

A small β-VAE encoder q_φ compresses *how* something was said into a latent **z** of a few nats. The same z is then read by every module that talks back:
- a frozen LLM, through learned soft prompts g_ψ;
- a TTS voice policy;
- a 3-D avatar;
- a z-conditioned **flow-matching** face generator.

Every large model stays frozen and swappable.

| | |
|---|---|
| Problem statement (revised, traceable to the submitted proposal) | [docs/PROBLEM_STATEMENT_v2.md](docs/PROBLEM_STATEMENT_v2.md) |
| Results report (RQ1–RQ4) | [docs/REPORT.md](docs/REPORT.md) |
| Product framing, personas, demo script | [docs/PRODUCT.md](docs/PRODUCT.md) |
| Experiment log | [docs/EXPERIMENTS.MD](docs/EXPERIMENTS.MD) |
| Background concepts / original plan | [docs/CONCEPTS.md](docs/CONCEPTS.md), [docs/PLAN.MD](docs/PLAN.MD) |

```
mic ─► VAD ─┬─► Whisper ASR ─► transcript t ─────────────────────────────────┐
            └─► WavLM-base+ ─► q_φ (β-VAE, capacity C nats) ─► z_user ──► g_ψ ─► 8 soft tokens
                                    │                                         ▼
                                    │                          frozen Llama-3.1-8B-Instruct ─► reply
                                    └─► p(e|z) ─► policy ─► z_agent ─┬─► Kokoro TTS (rate + style blend)
                                                                     ├─► TalkingHead 3-D (mood)
                                                                     └─► flow-matching face (CFM-DiT + c_ω(z))
```

## Research questions (answers in the [report](docs/REPORT.md))

- **RQ1, rate–distortion and leakage.** How many nats of z are needed before emotion becomes decodable, and does a decoder conditioned on a neutral reference from the same speaker keep speaker identity out of z?
- **RQ2, "present ≠ used".** Ultravox's own audio tokens linearly encode emotion. Do its replies use it? And can a few-nat z, passed through soft prompts, make a *modular* cascade affect-aware?
- **RQ3, per-consumer information budget.** One z feeds several consumers. How much rate does the LLM need, and how much does the face?
- **RQ4, real time.** Does the z-conditioned flow-matching face keep its conditioning at 1–2 Euler steps?

## Repository map

```
bhaavsetu/
  data/        cremad.py (feature/target tensors), posteriors.py (cached q_φ posteriors, z prototypes)
  features/    wavlm.py (layers 3/6/9/12), prosody.py (74-d F0/energy stats + contours)
  models/      para_encoder.py (q_φ β-VAE / VIB, speaker-ref decoder, GRL adversary)
               soft_prompt.py  (g_ψ: z -> k soft tokens spliced into a frozen Llama)
  face/        cfm_z.py (flowavatar CFM-DiT + zero-init c_ω(z), CFG on z, Euler sampler)
  train/       stage1_vae.py, stage2_softprompt.py, stage3_face.py
  llm/         prompts.py (persona, teacher, ambiguous text pool), model.py (Llama helpers)
  eval/        rd_curve.py (RQ1), conflict.py (RQ2/3-LLM), face.py (RQ3-face/RQ4)
               + Week-1 harness: wer, utmos, sim, emotion, prosody
scripts/       cremad_manifest.py, precompute_cremad.py, sweep_capacity.py, probe_ultravox.py,
               gen_teacher_replies.py, face_encode_shards.py
demo/          server.py (live app), affect.py, face_worker.py, static/ (UI + vendored TalkingHead)
third_party/   flowavatar/ (vendored model code from the author's earlier flow-matching avatar project)
tests/         KL vs Monte Carlo, one-batch overfit, zero-init equivalence of g_ψ and c_ω
reports/       committed figures and result tables
```

## Setup

The experiments ran on one A6000 (48 GB) using the flowavatar virtual environment (Python 3.10, torch 2.7.1 cu118, transformers 4.51.3). The pins are in [requirements.txt](requirements.txt).

External assets are found through environment variables. The defaults point to sibling directories of this repo:

| variable | default | what |
|---|---|---|
| `FLOWAVATAR_ROOT` | `../flowavatar` | face VAE + CFM checkpoints, CREMA-D face shards, Kokoro, WavLM-base-plus |
| `LLAMA_DIR` | `../Meta-Llama-3.1-8B-Instruct` | frozen LLM (training/eval) |
| `ULTRAVOX_DIR` | `../ultravox-v0_6-llama-3_1-8b` | end-to-end reference + demo LLM (same Llama weights) |
| `WHISPER_DIR` | `../whisper-large-v3-turbo` | demo ASR |
| `WAVLM_DIR` | `$FLOWAVATAR_ROOT/checkpoints/wavlm-base-plus` | q_φ input features |

CREMA-D audio is expected at `data/raw/cremad/AudioWAV`; here it is a symlink into flowavatar's copy.

## Reproduce

Run everything from the repo root. `PY=../flowavatar/.venv/bin/python`.

```bash
# 1. data + features (~20 min)
$PY scripts/cremad_manifest.py                 # speaker-disjoint 73/9/9 split, seed 1337
$PY scripts/precompute_cremad.py               # WavLM layers 3/6/9/12 + 74-d prosody

# 2. RQ1: capacity sweep (~1 min per run) and R–D evaluation
$PY scripts/sweep_capacity.py                  # unsup / vib / no-s / adversary / seeds
$PY -m bhaavsetu.eval.rd_curve                 # -> runs/rd/summary.csv, reports/figures/rd_curve.png

# 3. RQ2: is emotion present in Ultravox's audio tokens?
$PY scripts/probe_ultravox.py                  # -> runs/probe/ultravox.json

# 4. RQ2/RQ3-LLM: teacher dialogues, g_ψ per capacity, conflict set
$PY scripts/gen_teacher_replies.py --split train
for C in 1 4 16; do $PY -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C$C/ckpt.pt --name gpsi_vib_C$C; done
$PY -m bhaavsetu.eval.conflict generate --ultravox --tag-vae runs/vae/vib_C4/ckpt.pt
$PY -m bhaavsetu.eval.conflict judge && $PY -m bhaavsetu.eval.conflict report
$PY scripts/gen_teacher_replies.py --split heldout --samples 2
$PY -m bhaavsetu.eval.llm_ce --bridges runs/stage2/gpsi_vib_C{1,4,16}/gpsi.pt   # judge-free I-hat (nats)
# C=4 seeds, contrastive variant and its batch-size control (then: llm_ce --merge, conflict generate --append)
for s in 1 2; do $PY -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C4/ckpt.pt --name gpsi_vib_C4_s$s --seed $s; done
$PY -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C4/ckpt.pt --name gpsi_vib_C4_nce --contrast 2 --bs 5 --steps 1200
$PY -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C4/ckpt.pt --name gpsi_vib_C4_bs5 --bs 5 --steps 1200

# 5. RQ3-face/RQ4: z-conditioned flow-matching face
$PY scripts/face_encode_shards.py
$PY -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --name face_vib_C4
$PY -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C16/ckpt.pt --name face_vib_C16
$PY -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --name face_noz --no-z
$PY -m bhaavsetu.train.stage3_reflow --teacher runs/face/face_vib_C4/ckpt.pt --name face_vib_C4_reflow --steps 2000
$PY -m bhaavsetu.eval.face --models runs/face/*/ckpt.pt

# 6. voice policy check, then copy tables/figures into reports/
$PY -m bhaavsetu.eval.voice_policy --device cpu
$PY scripts/export_results.py

# tests
$PY -m pytest tests -q
```

## Live demo

```bash
CUDA_VISIBLE_DEVICES=0 $PY demo/server.py          # http://localhost:5004  (≈23 GB VRAM)
DEMO_LLM=0 $PY demo/smoke_test.py                  # no-LLM check of WS, affect, TTS and face paths
CUDA_VISIBLE_DEVICES=0 $PY demo/e2e_test.py        # angry vs happy reading through every LLM mode
```

The demo has these controls:
- **LLM mode:** Ultravox e2e, text only, emotion tag, or BhaavSetu z. All four run on the same frozen Llama weights.
- **Avatar:** TalkingHead 3-D or FlowAvatar (z-face, 1/2/4 steps).
- **Policy:** empathic or mirror.
- **Persona:** home companion or customer support.
- **Microphone or "same words, different delivery"**: replays CREMA-D clips from held-out speakers.

Defaults: the C = 16 bridge (`BHAAVSETU_GPSI`) and the 1-step reflow face (`BHAAVSETU_FACE`). Replayed clips are restricted to those q_φ reads as the requested emotion (see REPORT, Demo).

It also shows a live affect meter (p(e|z) and the rate in nats) and a per-stage latency readout. A walkthrough script is in [docs/PRODUCT.md §5](docs/PRODUCT.md).

## Provenance

- `third_party/flowavatar/` and the face checkpoints come from the author's earlier, unsubmitted flow-matching avatar project. The code is vendored unchanged; see its NOTICE.
- The demo server merges the author's earlier Ultravox + Kokoro + TalkingHead/flowavatar demo apps.
- Licenses of datasets, models and libraries are listed in [docs/LICENSES.md](docs/LICENSES.md).
