"""Speaker-similarity judge: x-vector cosine (microsoft/wavlm-base-plus-sv, WavLMForXVector, 512-d).

Why two numbers (Week1.MD B.2, PLAN §3):
  sim_agent = cos(xvec(output), xvec(agent reference))   should be HIGH: the reply is in the agent's voice
  sim_user  = cos(xvec(output), xvec(user input))        the speaker-LEAK check: should be low and stay
                                                          flat as capacity C grows (z must carry *how*,
                                                          not *who*)
On the ground-truth run the "output" *is* the user input, so sim_user = 1.0 by construction and
sim_agent is high only for ex02 (the agent voice is an ex02 clip). That is the expected ceiling row.

Model : feature extractor + WavLMForXVector from transformers, eval mode on `device`.
Input : 16 kHz float32; fe(wav, sampling_rate=16000, return_tensors="pt")
Output: model(**inputs).embeddings -> [1, 512]; L2-normalise, then cosine = dot product.

Checks:
  - embed(x) twice -> cosine 1.0;
  - two clips of the same speaker (ex02_default_*) -> high (the model card uses 0.86 as the
    same-speaker threshold); ex01 vs ex02 clips -> clearly lower.
  - Week1.MD E.6: if sim_user ≈ sim_agent ≈ 0.9 for everything you are embedding the agent clip in
    both slots.
Cache the agent x-vector in a module global keyed by ref["agent"]["id"]: it is the same clip for
every utterance. Use ref["gt"]["xvec"] for the user side when it exists (the judge_gt cache), else
embed ref["gt_wav16"].

Run (GPU box, repo root; ground-truth ceiling row, this judge alone):
  python -m bhaavsetu.eval.run --pred gt --manifest data/manifests/expresso_read_test.jsonl --judges sim
"""
import numpy as np
import torch
from transformers import AutoFeatureExtractor, WavLMForXVector

from bhaavsetu.eval.common import model_path

XVEC_PATH = model_path("wavlm-base-plus-sv", "microsoft/wavlm-base-plus-sv")

_model = None
_fe = None
_device = "cpu"
_agent_xvec = {}  # agent id -> unit-norm numpy [512]


def load(device="cuda"):
    """Load AutoFeatureExtractor + WavLMForXVector from XVEC_PATH into the module globals."""
    global _model, _fe, _device
    _device = device
    # The feature extractor turns raw samples into the model's input format (normalisation, framing).
    # Both must come from the same checkpoint, or the embeddings are meaningless.
    _fe = AutoFeatureExtractor.from_pretrained(XVEC_PATH)
    _model = WavLMForXVector.from_pretrained(XVEC_PATH).to(device).eval()


def embed(wav16):
    """1-D float32 numpy at 16 kHz -> unit-norm numpy float32 [512]."""
    # return_tensors="pt" gives PyTorch tensors; sampling_rate lets the extractor check the rate.
    # .to(_device) moves every tensor in the batch dict to the same device as the model.
    inputs = _fe(wav16, sampling_rate=16000, return_tensors="pt").to(_device)
    with torch.inference_mode():
        emb = _model(**inputs).embeddings  # shape [1, 512]
    # Back to a plain numpy vector: the harness JSON writer can't serialise torch tensors.
    vec = emb[0].cpu().numpy().astype(np.float32)
    # L2 normalise: divide by the vector's length so every embedding has length 1. After this,
    # cosine similarity is just a dot product. The small epsilon avoids dividing by zero.
    return vec / (np.linalg.norm(vec) + 1e-12)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def score(pred_wav16, ref):
    """-> {"sim_agent": float, "sim_user": float, "xvec": list[512]}"""
    if _model is None:
        load(ref.get("device", "cuda"))
    agent = ref["agent"]
    if agent["id"] not in _agent_xvec:
        _agent_xvec[agent["id"]] = embed(agent["wav16"])

    xvec = embed(pred_wav16)
    if ref.get("pred_is_gt"):
        user_xvec = xvec
    elif ref.get("gt") and ref["gt"].get("xvec") is not None:
        user_xvec = np.asarray(ref["gt"]["xvec"], dtype=np.float32)
    else:
        user_xvec = embed(ref["gt_wav16"])

    return {
        "sim_agent": cosine(xvec, _agent_xvec[agent["id"]]),
        "sim_user": cosine(xvec, user_xvec),
        "xvec": xvec,
    }
