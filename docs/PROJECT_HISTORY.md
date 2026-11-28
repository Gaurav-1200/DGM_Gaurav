# Project history and scope changes

This file keeps the short project history separate from the final report. The Git log remains the authoritative record of implementation changes.

## Starting point

The original proposal in [`PROBLEM_STATEMENT.MD`](../PROBLEM_STATEMENT.MD) described a broad Indian, multilingual, real-time avatar. It proposed Expresso, Qwen3, and a learned expressive F5-TTS path, with the paralinguistic latent as the central idea.

## What changed

- **Expresso → CREMA-D.** The early Expresso preprocessing and evaluation harness were useful milestone work, but CREMA-D’s repeated neutral sentences across six acted emotions gave the final experiments a cleaner lexical/acoustic conflict set and speaker-disjoint evaluation.
- **Qwen3 → Llama-3.1.** The frozen LLM changed to Llama-3.1-8B-Instruct so the modular comparison could share weights with the Ultravox reference.
- **F5-TTS → talking-face DiT.** The proposed learned TTS flow-matching experiment did not fit the available single-GPU budget. The flow-matching and one-step reflow question was tested on the smaller FlowAvatar talking-face decoder instead.
- **Learned TTS → explicit demo policy.** The live demo uses Kokoro with an explicit speaking-rate/style policy. A learned `z`-conditioned TTS decoder was not completed and is listed as future work.

The final scope is therefore narrower than the initial vision: it studies whether a compact latent can transmit delivery information to modular consumers, with the talking-face path serving as the generative flow-matching experiment.
