"""Shared helpers for the evaluation harness: manifest/audio loading, model paths, JSON I/O.

Run everything from the repo root; manifest paths are relative to it (same convention as
scripts/precompute_features.py).
"""
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml

SR = 16000  # every judge consumes 16 kHz mono float32 in [-1, 1]

# Model weights: local directory on the GPU box, falling back to the hub id.
MODEL_ROOT = Path(os.environ.get("BHAAVSETU_MODELS", "/group-volume/g.gaurav0"))


def model_path(local_name, hub_id):
    """`<MODEL_ROOT>/<local_name>` if it exists, else `hub_id` (download on first use)."""
    local = MODEL_ROOT / local_name
    return str(local) if local.exists() else hub_id


def read_manifest(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_wav16(path):
    """Any wav (24 kHz F5 output, 48 kHz raw, stereo) -> 1-D float32 numpy at 16 kHz in [-1, 1].

    No loudness/peak normalisation: judge inputs must get the same treatment for every system,
    and energy is a feature we want to keep.
    """
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[0] == 0:
        raise ValueError(f"{path}: empty audio")
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != SR:
        x = soxr.resample(x, sr, SR, quality="VHQ")
    x = np.ascontiguousarray(x, dtype=np.float32)
    peak = float(np.abs(x).max())
    if peak > 1.0 + 1e-3:
        raise ValueError(f"{path}: peak {peak:.3f} > 1, int16 not scaled?")
    return x


def load_agent_voice(yaml_path):
    """configs/agent_voice.yaml -> dict with the yaml fields plus `wav16` (numpy, 16 kHz)."""
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    for key in ("id", "text", "wav16"):
        if key not in cfg:
            raise KeyError(f"{yaml_path}: missing '{key}'")
    agent = dict(cfg)
    agent["wav16_path"] = cfg["wav16"]
    agent["wav16"] = load_wav16(cfg["wav16"])
    return agent


def pad_to_min_seconds(wav16, min_s=1.0):
    """Right-pad with silence to at least `min_s`; returns (wav, was_padded)."""
    need = int(round(min_s * SR)) - len(wav16)
    if need <= 0:
        return wav16, False
    return np.pad(wav16, (0, need)), True


# ---------------------------------------------------------------- JSON I/O

def is_scalar(v):
    return v is None or isinstance(v, (str, bool, int, float, np.integer, np.floating, np.bool_))


def to_jsonable(v, ndigits=5):
    """numpy -> plain python; arrays are rounded so cached contours stay small."""
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float):
        return None if (v != v) else v  # NaN is not valid JSON
    if isinstance(v, np.ndarray):
        return np.round(v.astype(np.float64), ndigits).tolist()
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x, ndigits) for x in v]
    if isinstance(v, dict):
        return {str(k): to_jsonable(x, ndigits) for k, x in v.items()}
    return v


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
