# BhaavSetu — Working Notes

Technical notes on dataset splits, feature caches, and model hyperparameters. See [PROBLEM_STATEMENT_v2.md](PROBLEM_STATEMENT_v2.md) for the scope revision and [REPORT.md](REPORT.md) for final results.

## 1. Milestone 1 (Expresso `read`)

- Retained 7 read styles: `default`, `confused`, `enunciated`, `happy`, `laughing`, `sad`, `whisper` (dropped `emphasis`, `essentials`, `longform`, and `singing`; `longform` reuses utterance IDs like `ex01_default_00001`).
- Split with seed `1337`: `ex04` held out as unseen speaker; `ex01`–`ex03` stratified 90/5/5 within `(speaker, style)`.

| split       | utterances |
| ----------- | ---------: |
| train       |       7113 |
| dev         |        398 |
| test        |        398 |
| spk_holdout |       2645 |
| **total**   |  **10554** |

- **Evaluation harness (`bhaavsetu/eval/`):**
  - Entry point: `python -m bhaavsetu.eval.run --pred {gt|DIR} --manifest ...`.
  - Inputs are 16 kHz mono float32 resampled with `soxr` VHQ without peak/loudness normalization.
  - Model weights resolve under `$BHAAVSETU_MODELS/<name>` (falling back to Hugging Face hub IDs): `faster-whisper-large-v3`, `whisper-large-v3`, `wavlm-base-plus-sv`, `emotion2vec_plus_large`, plus `UTMOS` from `torch.hub`.
  - `emotion2vec+` returns 9 classes (`angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown`); `<unk>` is mapped to `unknown` via `emotion.LABEL_ALIASES`, and clips under 1 s are zero-padded and flagged `emo_padded`.
  - Prosody (`bhaavsetu/eval/prosody.py`): 10 ms frames via `pyworld` harvest + stonemask, RMS energy over 25 ms / 10 ms in dB, z-scored per utterance before exact numpy DTW alignment (`prosody.dtw_path`).
  - Agent voice (`configs/agent_voice.yaml`): `ex02_default_00221` (6.04 s, train split).

---

## 2. Final CREMA-D Pipeline

### Data
- 7,442 clips, 91 actors, 6 emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`), 12 fixed sentences.
- Speaker-disjoint split (`seed 1337`): train 73 actors (5,966 clips), dev 9 actors (738 clips), test 9 actors (738 clips).
- Face shards follow `flowavatar`'s 90/10 *within-actor* split (6,707 train / 728 val clips) because the face model uses a learned speaker identity embedding per actor.

### Features
- **WavLM-base-plus** layers 3, 6, 9, 12 at 50 Hz (`fp16`, shape `[4, T, 768]`, clipped to 251 frames / 5.0 s).
- **74-d prosody vector** (`bhaavsetu/features/prosody.py`, `librosa.pyin` F0 in semitones re 100 Hz + RMS energy): 10 summary statistics + 32-point F0 and energy contours.

### Stage 1: `q_φ` β-VAE
- Encoder: learned softmax layer mix → LayerNorm/Linear 256 → attentive statistics pooling → `μ, log σ²` (`d = 16`, clamped to `[-10, 5]`; 0.37 M parameters).
- Decoder `p(x | z, s, t)`: `x` = standardized `[74-d prosody | 768-d pooled L9 mean]` (WavLM dims weighted by `74/768`); `s` = leave-one-out neutral mean `x` for the same speaker; `t` = sentence embedding.
- Loss: `recon + β |KL − C|`, `β = 50`, `C` linearly annealed over the first 30% of 4,000 steps. VIB variant adds `λ · CE(e | z)` (`λ = 1`); GRL adversary uses `λ = 0.1`.

### Stage 2: `g_ψ` Soft Prompts
- 8 placeholder tokens (`<|reserved_special_token_10|>`) placed after `[Delivery cues: ...]` in the user turn; replaced with `P_0 + MLP(z)`, where `P_0` comes from `" the speaker's tone of voice sounds like this"` and the MLP output layer is zero-initialized.
- Privileged teacher: frozen Llama-3.1-8B-Instruct told the emotion in brackets (89 train texts × 6 emotions × 3 = 1,602 replies; stage directions stripped). Note that strong lexical priors in certain prompts can bias teacher replies (e.g., *"Another meeting got added"*).
- Training: 600 steps, batch 16, `lr = 3e-4` one-cycle, gradient checkpointing, random training-clip `z` matching the item's emotion.

### Stage 3: Face (`c_ω` + Reflow)
- `flowavatar` CFM-DiT (depth 8, dim 384) + zero-initialized `c_ω(z)` (`16 → 384 → 384`) added to the per-frame adaLN trunk; `z`-dropout `p = 0.1` for independent classifier-free guidance (`v = v_unc + s_a (v_noz - v_unc) + s_z (v_full - v_noz)`).
- Actor 1001 (the demo portrait) corresponds to speaker index `0` in the base checkpoint.
