# Eval summary: ground truth

- manifest: data/manifests/expresso_read_test.jsonl
- utterances: 398; with errors: 0
- judges: prosody
- agent voice: configs/agent_voice.yaml
- commit: 78f3ef5; date: 2026-10-16T11:12
- files: runs/eval/gt/expresso_read_test/metrics.csv

## Overall (mean ± std over utterances)

| metric | mean | std | n |
|---|---:|---:|---:|
| wer | 0.06868 | 0.182 | 398 |
| utmos | 3.418 | 1.07 | 398 |
| sim_agent | 0.6382 | 0.2 | 398 |
| sim_user | 1 | 5.44e-08 | 398 |
| emo_correct | 0.4296 | 0.495 | 398 |
| emo_conf | 0.9057 | 0.158 | 398 |
| f0_r | 1 | 8.92e-17 | 375 |
| f0_rmse_st | 0 | 0 | 375 |
| energy_r | 1 | 6.93e-17 | 398 |
| f0_mean_hz | 191.6 | 47.6 | 375 |
| f0_std_st | 4.634 | 1.27 | 375 |
| voiced_ratio | 0.6623 | 0.26 | 398 |
| speaking_rate_wps | 2.292 | 0.631 | 398 |
| asr_dropped_segments | 0 | 0 | 398 |
| emo_padded | 0 | 0 | 398 |
| energy_mean_db | -28.94 | 3.64 | 398 |
| energy_rmse_db | 0 | 0 | 398 |
| n_aligned | 235 | 159 | 398 |

## Per style

| style | n | wer | utmos | sim_agent | sim_user | emo_correct | emo_conf | f0_r | f0_rmse_st | energy_r | f0_mean_hz | f0_std_st | voiced_ratio | speaking_rate_wps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confused | 57 | 0.0232 | 3.93 | 0.614 | 1 | 0.0526 | 0.885 | 1 | 0 | 1 | 189 | 4.59 | 0.77 | 2.16 |
| default | 56 | 0.036 | 4.24 | 0.644 | 1 | 0.232 | 0.914 | 1 | 0 | 1 | 191 | 4.56 | 0.749 | 2.82 |
| enunciated | 57 | 0.0409 | 4.31 | 0.676 | 1 | 0.316 | 0.886 | 1 | 0 | 1 | 187 | 4.42 | 0.783 | 1.71 |
| happy | 57 | 0.0219 | 3.81 | 0.643 | 1 | 0.702 | 0.949 | 1 | 0 | 1 | 216 | 5.27 | 0.773 | 2.55 |
| laughing | 57 | 0.0489 | 2.36 | 0.662 | 1 | 0.947 | 0.98 | 1 | 0 | 1 | 216 | 5.05 | 0.769 | 2.09 |
| sad | 57 | 0.0254 | 3.81 | 0.561 | 1 | 0.719 | 0.925 | 1 | 0 | 1 | 177 | 3.75 | 0.73 | 2.29 |
| whisper | 57 | 0.284 | 1.48 | 0.667 | 1 | 0.0351 | 0.801 | 1 | 0 | 1 | 148 | 4.9 | 0.0631 | 2.43 |

## Per speaker

| speaker | n | wer | utmos | sim_agent | sim_user | emo_correct | emo_conf | f0_r | f0_rmse_st | energy_r | f0_mean_hz | f0_std_st | voiced_ratio | speaking_rate_wps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ex01 | 132 | 0.0796 | 3.3 | 0.516 | 1 | 0.447 | 0.89 | 1 | 0 | 1 | 173 | 5.19 | 0.639 | 2.15 |
| ex02 | 133 | 0.081 | 3.64 | 0.892 | 1 | 0.429 | 0.943 | 1 | 0 | 1 | 241 | 4.61 | 0.647 | 2.32 |
| ex03 | 133 | 0.0455 | 3.31 | 0.505 | 1 | 0.414 | 0.883 | 1 | 0 | 1 | 162 | 4.12 | 0.701 | 2.41 |

## Emotion judge: style × predicted class (counts)

| style \ emo_pred | angry | disgusted | happy | neutral | other | sad | surprised | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| confused | 1 | 2 | 9 | 18 | 3 | 15 | 0 | 9 |
| default | 0 | 0 | 32 | 13 | 1 | 5 | 1 | 4 |
| enunciated | 4 | 1 | 14 | 18 | 1 | 7 | 1 | 11 |
| happy | 1 | 0 | 40 | 4 | 1 | 0 | 9 | 2 |
| laughing | 0 | 1 | 54 | 0 | 0 | 2 | 0 | 0 |
| sad | 0 | 3 | 3 | 5 | 4 | 41 | 0 | 1 |
| whisper | 0 | 5 | 28 | 2 | 2 | 11 | 7 | 2 |

## Emotion judge: emotion_coarse × predicted class (counts)

| emotion_coarse \ emo_pred | angry | disgusted | happy | neutral | other | sad | surprised | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| happy | 1 | 1 | 94 | 4 | 1 | 2 | 9 | 2 |
| neutral | 4 | 1 | 46 | 31 | 2 | 12 | 2 | 15 |
| other | 1 | 7 | 37 | 20 | 5 | 26 | 7 | 11 |
| sad | 0 | 3 | 3 | 5 | 4 | 41 | 0 | 1 |
