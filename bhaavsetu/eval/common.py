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

MODEL_ROOT = Path(os.environ.get("BHAAVSETU_MODELS", "/group-volume/g.gaurav0"))


def model_path(local_name, hub_id):
    """`<MODEL_ROOT>/<local_name>` if it exists, else HF id."""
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