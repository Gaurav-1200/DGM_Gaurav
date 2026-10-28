"""Emotion judge: emotion2vec+ large (FunASR, iic/emotion2vec_plus_large), 9 classes.

Why: this is the public, paper-comparable y-axis of the rate–distortion curve. It is also blind to
whisper / confused (mapped to `other` in configs/data/style_map.yaml), which is why a fine-style
probe is added in Week 2/3. On ground truth, accuracy for `other` will be far from 100 %: write the
number down, it is a finding about the judge, not a bug.

Model : from funasr import AutoModel; AutoModel(model=EMO_PATH)  (add hub="hf" if loading by hub id
        from Hugging Face instead of ModelScope).
Call  : model.generate(wav16, granularity="utterance", extract_embedding=False)
        -> [{"labels": ['生气/angry', ...9 items], "scores": [9 floats summing to 1], ...}]
        Labels are "中文/english": keep the part after "/". The 9th label is the bare token "<unk>"
        (no Chinese prefix); LABEL_ALIASES maps it to our "unknown". Scores are softmax
        probabilities, not raw logits; we cache them as `emo_probs` (Week1.MD calls this slot
        emo_logits). GT finding (2026-10-16): 91/398 test clips put > 1 % of mass on <unk>, 27 of
        them > 50 % (mostly enunciated / whisper / default), so `unknown` is a real prediction.
Input : 16 kHz float32. Week1.MD E.4: pad to >= 1 s with silence first and record that you did.

Checks:
  - probabilities sum to 1 and len == 9, in the order of EMO_CLASSES (reorder by label if not);
  - an ex01_happy_* clip should put most mass on happy; ex01_whisper_* will land on other/neutral.

Run (GPU box, repo root; ground-truth ceiling row, this judge alone):
  python -m bhaavsetu.eval.run --pred gt --manifest data/manifests/expresso_read_test.jsonl --judges emotion
"""
from pathlib import Path

import numpy as np

from bhaavsetu.eval.common import model_path, pad_to_min_seconds

EMO_PATH = model_path("emotion2vec_plus_large", "iic/emotion2vec_plus_large")
EMO_CLASSES = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]
# Model label (after "中文/" is stripped and lower-cased) -> EMO_CLASSES name.
LABEL_ALIASES = {"<unk>": "unknown", "unk": "unknown"}
MIN_SECONDS = 1.0

_model = None


def load(device="cuda"):
    """Load the FunASR AutoModel into the module global (device via the `device=` kwarg)."""
    global _model
    from funasr import AutoModel  # imported here so the harness imports on machines without funasr

    # model_path() returns a local directory when it exists, otherwise the Hugging Face id.
    # funasr defaults to ModelScope, so a hub id needs hub="hf" to be fetched from Hugging Face.
    source_kwargs = {} if Path(EMO_PATH).exists() else {"hub": "hf"}
    _model = AutoModel(model=EMO_PATH, device=device,  trust_remote_code=False, weights_only=True,**source_kwargs)


def predict(wav16):
    """1-D float32 numpy at 16 kHz (already >= 1 s) -> (labels: list[str] (english), probs: list[float])."""
    # granularity="utterance" gives one prediction for the whole clip (not per frame).
    # extract_embedding=False skips returning the 1024-d embedding; we only need the scores here.
    # generate returns a list with one dict per input; we passed one clip, so take index 0.
    result = _model.generate(wav16, granularity="utterance", extract_embedding=False)[0]
    # labels look like "生气/angry"; score() does the parsing. Here we only pair each label
    # with its probability, so the two lists stay aligned by position.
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
        # Fail on the label drift itself, not on the probability sum it would cause downstream.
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
