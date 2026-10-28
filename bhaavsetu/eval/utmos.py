"""Naturalness judge: UTMOS22-strong (predicted MOS, 1–5).

Why: a style gain that makes the speech sound synthetic is not a gain. UTMOS is the second
"did we break the TTS" guard next to WER. On ground truth expect ~3.5–4.5 for Expresso studio audio;
whispered clips usually score lower (that is a judge property, write it down).

Model: torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
Input : 16 kHz mono float32 in [-1, 1], shape [B, N]   (the loader guarantees this; see Week1.MD E.3)
Call  : predictor(wave_tensor, sr=16000) -> tensor [B] of MOS

Checks:
  - the same clip twice gives the same number (the model is deterministic);
  - a clip of white noise at -20 dBFS should score ~1–2, clean speech ~4;
  - if everything is ~1.0, the input is not float in [-1, 1] or not 16 kHz.
Offline GPU box: clone https://github.com/tarepan/SpeechMOS once and use
  torch.hub.load("<clone dir>", "utmos22_strong", source="local").

Run (GPU box, repo root; this judge alone on the ground-truth ceiling row):
  python -m bhaavsetu.eval.run --pred gt --manifest data/manifests/expresso_read_test.jsonl --judges utmos
"""
import torch

from bhaavsetu.eval.common import MODEL_ROOT

# Offline GPU box: a clone of the SpeechMOS repo at <MODEL_ROOT>/SpeechMOS is used in preference
# to downloading from GitHub on every fresh process.
REPO_LOCAL = MODEL_ROOT / "SpeechMOS"
REPO_HUB = "tarepan/SpeechMOS:v1.2.0"

_model = None
_device = "cpu"


def load(device="cuda"):
    """Load the predictor once onto `device`, eval mode; store it in the module globals."""
    global _model, _device
    _device = device
    if REPO_LOCAL.exists():
        _model = torch.hub.load(str(REPO_LOCAL), "utmos22_strong", source="local")
    else:
        _model = torch.hub.load(REPO_HUB, "utmos22_strong", trust_repo=True)
    # eval(): turns off training-only behaviour (dropout etc.). The hub usually returns eval mode
    # already, but being explicit costs nothing and protects against a changed upstream default.
    _model = _model.to(device).eval()


def predict(wav16):
    """1-D float32 numpy at 16 kHz -> float MOS.

    Hint: torch.from_numpy(wav16)[None].to(_device); run under torch.inference_mode(); .item().
    """
    # as_tensor: makes a tensor from the numpy array without copying when it can, and converts
    # the dtype if needed (float64 would make the model error out). [None] adds the batch axis
    # so the shape goes from [N] to [1, N], which is what the predictor expects.
    x = torch.as_tensor(wav16, dtype=torch.float32)[None].to(_device)
    # inference_mode: no autograd bookkeeping, so less memory and faster. Nothing here needs grads.
    with torch.inference_mode():
        mos = _model(x, sr=16000)  # sr tells the predictor what rate the audio is at
    # mos has shape [1] (one clip in the batch). .item() pulls out a plain Python float.
    return mos[0].item()


def score(pred_wav16, ref):
    """-> {"utmos": float}"""
    if _model is None:
        load(ref.get("device", "cuda"))
    return {"utmos": float(predict(pred_wav16))}
