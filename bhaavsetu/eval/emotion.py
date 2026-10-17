"""Emotion judge: emotion2vec+ large (FunASR, iic/emotion2vec_plus_large), 9 classes.

this is the public, paper-comparable y-axis of the rate–distortion curve. It is also blind to
whisper / confused (mapped to `other` in configs/data/style_map.yaml), which is why a fine-style
probe is added in Week 2/3. On ground truth, accuracy for `other` will be far from 100 %:

Model : from funasr import AutoModel; AutoModel(model=EMO_PATH)  (add hub="hf" if loading by hub id
        from Hugging Face instead of ModelScope).
Call  : model.generate(wav16, granularity="utterance", extract_embedding=False)
Input : 16 kHz float32. Week1.MD E.4: pad to >= 1 s with silence first 
"""


from pathlib import Path

import numpy as np

from bhaavsetu.eval.common import model_path, pad_to_min_seconds


EMO_PATH = model_path("emotion2vec_plus_large", "iic/emotion2vec_plus_large")
EMO_CLASSES = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]
LABEL_ALIASES = {"<unk>": "unknown", "unk": "unknown"}
MIN_SECONDS = 1.0


_model = None


def load(device="cuda"):
    """Load the FunASR AutoModel into the module global (device via the `device=` kwarg)."""
    global _model
    from funasr import AutoModel  # imported here so the harness imports on machines without funasr

    source_kwargs = {} if Path(EMO_PATH).exists() else {"hub": "hf"}
    _model = AutoModel(model=EMO_PATH, device=device,  trust_remote_code=False, weights_only=True,**source_kwargs)


def predict(wav16):
    """1-D float32 numpy at 16 kHz (already >= 1 s) -> (labels: list[str] (english), probs: list[float])."""
    # granularity="utterance" gives one prediction for the whole clip (not per frame).
    # extract_embedding=False skips returning the 1024-d embedding instead of the scores here.
    # generate returns a list with one dict per input; we passed one clip, so take index 0.
    result = _model.generate(wav16, granularity="utterance", extract_embedding=False)[0]
    labels = list(result["labels"])
    probs = [float(p) for p in result["scores"]]
    return labels, probs

def score(pred_wav16, ref):
    """-> {"emo_pred": str, "emo_correct": int, "emo_conf": float, "emo_padded": int, "emo_probs": list[9]}"""
    if _model is None:
        load(ref.get("device", "cuda"))
    wav, padded = pad_to_min_seconds(pred_wav16, MIN_SECONDS)
    labels, probs = predict(wav)
    labels = [l.split("/")[-1].strip().lower() for l in labels]
    labels = [LABEL_ALIASES.get(l, l) for l in labels]
    if set(labels) != set(EMO_CLASSES) or len(labels) != len(EMO_CLASSES):
        raise ValueError(f"unexpected emotion labels {labels}; expected {EMO_CLASSES}")
    by_label = dict(zip(labels, probs))
    probs = np.array([by_label[c] for c in EMO_CLASSES], dtype=np.float64)
    if abs(probs.sum() - 1.0) > 1e-2:
        raise ValueError(f"emotion probabilities sum to {probs.sum():.3f}; labels={labels}")
    pred = EMO_CLASSES[int(probs.argmax())]
    target = ref["row"].get("emotion_coarse")
    return {
        "emo_pred": pred,
        "emo_correct": int(pred == target) if target is not None else None,
        "emo_conf": float(probs.max()),
        "emo_padded": int(padded),
        "emo_probs": probs,
    }