# BhaavSetu — Working Notes

Decisions and numbers only. For why each component exists, see [CONCEPTS.md](CONCEPTS.md).

## Data: Expresso `read`

- The `read` config has no `sympathetic` style, unlike what Week1.MD says. We kept 7 styles: default, confused, enunciated, happy, laughing, sad, whisper.
- Dropped `emphasis` (800), `essentials` (160), `longform` (8) and `singing` (11). `longform` clips reuse ids like `ex01_default_00001`, so keeping them would overwrite `default` wavs.
- Split with seed 1337. `ex04` is the speaker holdout; ex01–ex03 are split 90/5/5 within each (speaker, style) group.

| split       | utterances |
| ----------- | ---------: |
| train       |       7113 |
| dev         |        398 |
| test        |        398 |
| spk_holdout |       2645 |
| **total**   |  **10554** |

## Feature caches

Worked example: `ex01_confused_00001`, 2.748 s.

| cache         | shape          | rate                    | example     |
| ------------- | -------------- | ----------------------- | ----------- |
| `mel24`       | `[100, T]`     | T = N₂₄ // 256 + 1      | (100, 258)  |
| `wavlm_l12`   | `[T, 1024]`    | T = ⌊(N₁₆ − 400)/320⌋ + 1 | (137, 1024) |
| `whisper_enc` | `[T, 1280]`    | T = ⌈N₁₆ / 320⌉ (trimmed) | (138, 1280) |
| `asr`         | `.json`        | `text_asr`, `segments`, `n_dropped_segments`, `wer_vs_ref` | — |

N₂₄ and N₁₆ are the sample counts of the 24 kHz and 16 kHz wavs.

- `asr` uses faster-whisper large-v3, `language="en"`, `beam_size=1`, `vad_filter=True`; segments with `no_speech_prob > 0.6` are dropped and counted. WER is computed after the Whisper English normaliser, which lives once in `bhaavsetu/eval/wer.py` and is shared with the eval harness.

- All caches are stored as float16 `.npy`, one file per utterance, and the script skips files that already exist.
- Read wavs with `soundfile`, not `torchaudio.load`, which needs `torchcodec` in recent versions.

## Mel / Vocos

- The settings must match F5-TTS v1 and Vocos exactly: 24 kHz, n_fft 1024, hop 256, 100 mels, magnitude (power = 1), natural log, clamped at 1e-5.
- Silent frames have the value log(1e-5) ≈ −11.51.
- **Copy-synthesis check passed (2026-10-01):** turning a cached mel back into audio with Vocos sounded good and natural, so our mel settings are correct. This is also the best quality F5 can reach on a clip, since it can do no better than its vocoder.

## WavLM-large

- `hidden_states` has 25 entries: index 0 is the CNN output and 1–24 are the transformer layers, so `[12]` is transformer layer 12.
- Middle layers carry prosody and emotion best.
- Input normalisation: the original WavLM-Large was trained on waveforms normalised to zero mean and unit variance. See the open questions below.

## Eval harness (`bhaavsetu/eval/`)

- Entry point: `python -m bhaavsetu.eval.run --pred {gt|DIR} --manifest …`. Outputs go to `runs/eval/<pred>/<manifest>/{metrics.csv,summary.md,errors.log}`; per-utterance JSON goes to `data/cache/judge_gt/` for `--pred gt`, else `<out>/per_utt/`.
- Judge contract: `score(pred_wav16, ref) -> dict`; optional `load(device)`. Scalars → csv, arrays → JSON only. See CONCEPTS.md §5.2 for the `ref` dict.
- Judge inputs: 16 kHz mono float32, resampled with soxr VHQ, **no** peak/loudness normalisation.
- Model weights resolve to `$BHAAVSETU_MODELS/<name>` (default `/group-volume/g.gaurav0`) and fall back to the hub id: `faster-whisper-large-v3`, `whisper-large-v3` (normaliser spelling map only), `wavlm-base-plus-sv`, `emotion2vec_plus_large`. UTMOS comes from torch.hub.
- `wer.py` reuses the asr-cache settings (`language=en`, `beam_size=1`, `vad_filter=True`, drop `no_speech_prob > 0.6`). The GT run's WER should match `data/cache/asr/<id>.json` `wer_vs_ref`; if it doesn't, something differs between the two code paths.
- emotion2vec+ returns softmax probabilities, cached as `emo_probs` (9, order: angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown). The model names the 9th class `<unk>`; `emotion.LABEL_ALIASES` maps it to `unknown`. The first GT run (2026-10-16) dropped that mass and errored on 91/398 test clips; 27 of them have > 50 % on `<unk>` and will now be predicted `unknown` (always wrong vs `emotion_coarse`). Clips shorter than 1 s are zero-padded and flagged `emo_padded`.
- Prosody: 10 ms frames; F0 via pyworld harvest + stonemask (Hz, 0 = unvoiced); energy RMS over 25 ms / 10 ms in dB. Contours are z-scored **per utterance** (not per speaker, as Week1.MD suggests) before DTW: Pearson r is unaffected either way, only the alignment path and RMSE are, and per-utterance needs no second pass over the corpus. Revisit if F0 r looks noisy. DTW is exact (numpy, anti-diagonal fill in `prosody.dtw_path`), not fastdtw, which has no Python 3.13 build. `python -m bhaavsetu.eval.prosody` runs a synthetic self-test.
- Agent voice: `ex02_default_00221` (6.04 s, train split, see `configs/agent_voice.yaml`). Picked by the rule "ex02 default, 5–8 s, clean text, no quotes/digits"; **still to be listened to** before `w01-cascade`. Consequence for the GT row: `sim_agent` is high only for ex02 utterances.
- Expected trivial values on the GT row: `sim_user = 1.0`, `f0_r = energy_r = 1.0`, `pred_dur = dur`.

## Open questions

- Does the HF `microsoft/wavlm-large` feature extractor have `do_normalize=True`? If it doesn't, normalise the waveform ourselves. Whichever we pick must be the same in caching, training and inference.

---

# v2 (CREMA-D revision): decisions and numbers

See [PROBLEM_STATEMENT_v2.md](PROBLEM_STATEMENT_v2.md) for why the revision happened, and [REPORT.md](REPORT.md) for results.

## Data: CREMA-D

- 7,442 clips, 91 actors, 6 emotions (angry, disgust, fear, happy, neutral, sad), 12 fixed sentences. Every sentence is spoken in every emotion, so the corpus *is* a lexical/acoustic conflict set.
- Speaker-disjoint split, seed 1337: train 73 actors / 5,966 clips, dev 9 / 738, test 9 / 738.
- Intensity codes LO/MD/HI/XX map to low/medium/high/unspecified. One file ends in `_X`, also unspecified. Only sentence IEO has graded intensities.
- `data/raw/cremad` is a symlink to flowavatar's copy, which is already 16 kHz mono.
- The face shards follow flowavatar's split: 90/10 *within* each actor (6,707 / 728 clips), because the face model needs a trained identity token for every speaker. So face-eval speakers are seen in training but the clips are not. The audio and LLM experiments use the speaker-disjoint split above.

## Features

- WavLM-base-plus layers 3, 6, 9 and 12 at 50 Hz, fp16, `data/cache/cremad/wavlm/<id>.npy`, shape [4, T, 768]. 7,422 clips in 443 s.
- 74-d prosody vector (`bhaavsetu/features/prosody.py`), from librosa pyin F0 in semitones re 100 Hz plus RMS energy:
  - 10 statistics: f0 mean/std/p5/p95/slope, voiced ratio, energy mean/std/p95, duration;
  - 32-point F0 and energy contours.

  7,442 clips in 672 s, no NaNs.
- q_φ uses up to 251 frames (5.0 s), which covers every CREMA-D clip; the demo clips longer input to the same length.

## q_φ β-VAE (stage 1)

- Encoder: a learned softmax mix of the 4 layers → LayerNorm/Linear 256 → attentive statistics pooling → μ, log σ² (d = 16, clamp [-10, 5]). 0.37 M parameters.
- Decoder p(x | z, s, t):
  - x = standardised [74-d prosody | 768-d pooled L9 mean]. The 768 WavLM dims are down-weighted by 74/768, so both halves count equally.
  - s = leave-one-out mean x of the same speaker's *neutral* clips.
  - t = sentence embedding.
- Loss: recon + β |KL − C|, β = 50, KL in nats summed over dimensions, C ramped linearly over the first 30 % of 4,000 steps. KL tracks C to within ±0.01 nats at the end of every run.
- VIB variant: + λ CE(e | z) with a linear emotion head on z, λ = 1. Ablations: no s, and a GRL speaker adversary (λ = 0.1).
- About 1 minute per run on cached features.

## g_ψ soft prompts (stage 2)

- 8 placeholder tokens (`<|reserved_special_token_10|>`) after the "[Delivery cues:" marker in the user turn. Each placeholder embedding is replaced with anchor P0 + MLP(z). P0 is initialised from the embeddings of " the speaker's tone of voice sounds like this". The MLP's last layer is zero-initialised, so g_ψ is z-independent at step 0 (tested).
- Teacher: the same frozen Llama-3.1-8B, told the emotion in brackets (privileged information). 89 train texts × 6 emotions × 3 samples = 1,602 replies, with stage directions stripped (the first run had `*concerned expression*`).
- Known teacher bias: for some texts the lexical prior wins. For example, "Another meeting got added" with a happy delivery still gets a stress-flavoured reply.
- 600 steps, batch 16, lr 3e-4 one-cycle, gradient checkpointing. About 1.9 s/step (≈19 min) while sharing the GPU with face training.
- z is sampled from q_φ(z | h) of a *random* train clip with the item's emotion, a different speaker each time.

## Face (stage 3)

- flowavatar CFM-DiT (depth 8, dim 384) plus c_ω(z) (16 → 384 → 384, zero-init output), added to the per-frame conditioning trunk that feeds adaLN.
- With z dropped (p = 0.1), the null-z embedding allows classifier-free guidance on z alone:
  v = v_unc + s_a (v_noz − v_unc) + s_z (v_full − v_noz).
- Zero-init equivalence with the base EMA model is exact (tested).
- In the base checkpoint, actor 1001 (the demo portrait) is speaker index 0. The old LoRA worker used 127, which belongs to a different checkpoint.

## Ops

- The 48 GB A6000 does not fit stage-2 training (≈34 GB), face training (≈10 GB) and the VAE sweep (≈12 GB, all features on the GPU) at once. Stage 2 hit an out-of-memory error, so the sweep was paused and resumed later with `--skip-done`.
- Don't `pkill -f` a pattern that appears in your own command line: it kills the calling shell.
