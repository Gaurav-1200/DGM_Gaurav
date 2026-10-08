# Weekly Progress Report — Week 1

**Focus:** Data pipeline, audio preprocessing, manifests, and feature caching

## Work Completed

* **Dataset staging:**

  * Downloaded the Expresso `read` subset to local cluster storage and modified the loader to read directly from Parquet files.
  * This avoids network dependency and rate limits during preprocessing.

* **Audio preprocessing:**

  * Retained seven spoken styles, filtered clips to 1–15 seconds, removed invalid transcripts, and generated standardized 24 kHz and 16 kHz audio.
  * The two sampling rates match the requirements of the TTS/vocoder and speech models used later in the pipeline, while duration filtering removes problematic samples.

* **Deterministic data splits:**

  * Created reproducible train/dev/test manifests for `ex01`–`ex03` and completely held out `ex04` as an unseen speaker.
  * The speaker-independent holdout lets me evaluate whether the learned paralinguistic representation generalizes beyond voices seen during training.

| Split           | Utterances |
| --------------- | ---------: |
| Train           |      7,113 |
| Dev             |        398 |
| Test            |        398 |
| Speaker Holdout |      2,645 |
| **Total**       | **10,554** |

* **Style-to-emotion mapping:**

  * Mapped the fine-grained Expresso styles to coarse emotion categories while retaining the original style labels.
  * This provides a common evaluation space for pretrained emotion models while allowing fine-grained style evaluation later.

* **Acoustic feature extraction:**

  * Implemented 24 kHz log-mel extraction and verified the audio pipeline using Vocos copy-synthesis. I also completed caching of WavLM Large Layer 12 features (`[T, 1024]`, 50 Hz).
  * These cached represenatation, I hope will reduces the GPU and computation overhead during latent encoder training.

* **ASR Models**

  * The faster whisper and whisper large weights are downloaded.
  * The script to extract features is in progress.

## Next Steps

1. Complete Whisper-large-v3 feature extraction and cache ASR outputs.
2. Implement evaluation for WER, UTMOS, speaker similarity, and F0 correlation.
3. Build the **ASR → LLM → F5-TTS** text-cascade baseline.
4. Establish the initial baseline results (`R = 0`).
5. Implement the first lightweight encoder to map WavLM features to the paralinguistic latent \(z\).
