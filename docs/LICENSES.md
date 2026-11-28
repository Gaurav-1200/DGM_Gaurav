## Datasets

- ylacombe/expresso (Week-1 preliminary work)
  - Creative Commons Attribution Non Commercial 4.0
- CREMA-D (Cao et al., 2014; 91 actors, 7,442 clips), used for every v2 experiment and the demo clips
  - Released under the Open Database License (ODbL v1.0); its contents are under the Database Contents License. Cite: H. Cao et al., "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset", IEEE Trans. Affective Computing, 2014.
  - The face shards (mouth-crop video) were prepared in the author's flowavatar project from the CREMA-D video release.
  - Media included in `submission/media/`, for research illustration only:
    - audio of three test-speaker clips (actors 1042, 1048, 1060, sentence TIE), inside the recorded demo turns;
    - the avatar portrait, a frame of CREMA-D actor 1001, and the mouth crops generated in that actor's likeness.

    These remain under CREMA-D's licence terms.

## Models

- wavlm-large (Week 1), wavlm-base-plus (v2: q_φ features, face audio features): Microsoft, see model card
- whisper-large-v3 (Week 1), whisper-large-v3-turbo (demo ASR): MIT
- Meta-Llama-3.1-8B-Instruct: the frozen LLM, the teacher, and the Ultravox backbone. Llama 3.1 Community License (use-based restrictions apply).
- ultravox-v0_6-llama-3_1-8b (fixie-ai): end-to-end reference and demo; see model card
- Qwen2.5-7B-Instruct: conflict-set judge. Apache-2.0
- Kokoro-82M (ONNX export) + voice packs: demo TTS. Apache-2.0
- Silero VAD: MIT
- flowavatar face VAE + CFM-DiT checkpoints: the author's own earlier work (fine-tuned here as stage 3)

## Code and client libraries

- `third_party/flowavatar/`: the author's own earlier project, vendored unchanged (see its NOTICE.md)
- `demo/static/vendor/`, all MIT:
  - `talkinghead.mjs`, `retargeter.mjs`, `dynamicbones.mjs`, `playback-worklet.js`, `lipsync-en.mjs`: @met4citizen/talkinghead 1.8.2
  - `three.module.js`, `three.core.js`, `addons/`: three.js 0.186.0
  - `headaudio.min.mjs`, `headworklet.min.mjs`, `model-en-mixed.bin`, `avatars/julia.glb`: met4citizen/HeadAudio
- Python packages (torch, transformers, scikit-learn, librosa, starlette, uvicorn, kokoro-onnx, onnxruntime, opencv-python): BSD / MIT / Apache-2.0, per package
