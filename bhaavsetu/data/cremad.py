"""CREMA-D tensors for the paralinguistic VAE, assembled from the precomputed caches.

For every clip:
    h     [4, T, 768] WavLM layers (padded to T_max), mask [T]
    x     standardised target = [prosody (74) | pooled WavLM layer-9 mean (768)]
    s     neutral reference of the same speaker = mean x over that speaker's *other* neutral clips
    t     sentence id (12), emo (6), spk (index within split)

Standardisation statistics come from the train split only.
"""
from pathlib import Path

import numpy as np
import torch

from bhaavsetu.eval.common import read_manifest
from bhaavsetu.features.prosody import PROSODY_DIM

CACHE = Path("data/cache/cremad")
EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad")
SENTENCES = ("IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI")
POOL_LAYER = 2  # index into features.wavlm.LAYERS -> transformer layer 9
T_MAX = 251     # 5.005 s at 50 Hz


def x_weights(wavlm_dim=768):
    """Prosody dims weigh 1; the 768 pooled-WavLM dims together weigh as much as the prosody block."""
    return np.concatenate([np.ones(PROSODY_DIM), np.full(wavlm_dim, PROSODY_DIM / wavlm_dim)]).astype(np.float32)


def speaker_refs(x, speakers, emotions):
    """Leave-one-out mean of x over each speaker's neutral clips."""
    s = np.zeros_like(x)
    for spk in np.unique(speakers):
        idx = np.where(speakers == spk)[0]
        neu = idx[emotions[idx] == EMOTIONS.index("neutral")]
        total, neu_set = x[neu].sum(0), set(neu.tolist())
        for i in idx:
            if i in neu_set and len(neu) > 1:
                s[i] = (total - x[i]) / (len(neu) - 1)
            else:
                s[i] = total / max(len(neu), 1)
    return s


class CremadSplit:
    def __init__(self, split, norm=None, device="cuda", load_h=True):
        self.rows = read_manifest(f"data/manifests/cremad_{split}.jsonl")
        ids = [r["id"] for r in self.rows]
        pros = np.load(CACHE / "prosody.npz")
        pos = {i: k for k, i in enumerate(pros["ids"])}
        prosody = pros["x"][[pos[i] for i in ids]]

        n = len(ids)
        h = np.zeros((n, 4, T_MAX, 768), np.float16) if load_h else None
        lengths = np.zeros(n, np.int64)
        pooled = np.zeros((n, 768), np.float32)
        for k, i in enumerate(ids):
            a = np.load(CACHE / "wavlm" / f"{i}.npy")[:, :T_MAX]
            lengths[k] = a.shape[1]
            pooled[k] = a[POOL_LAYER].astype(np.float32).mean(0)
            if load_h:
                h[k, :, : a.shape[1]] = a

        x_raw = np.concatenate([prosody, pooled], axis=1)
        if norm is None:
            norm = {"mean": x_raw.mean(0), "std": x_raw.std(0) + 1e-5}
        self.norm = norm
        x = (x_raw - norm["mean"]) / norm["std"]

        self.speakers = np.array([r["speaker"] for r in self.rows])
        self.spk_names = sorted(set(self.speakers))
        spk = np.array([self.spk_names.index(v) for v in self.speakers])
        emo = np.array([EMOTIONS.index(r["emotion"]) for r in self.rows])
        sent = np.array([SENTENCES.index(r["sentence"]) for r in self.rows])
        s = speaker_refs(x, self.speakers, emo)

        T = torch.as_tensor
        self.ids, self.n = ids, n
        self.x = T(x, dtype=torch.float32, device=device)
        self.s = T(s, dtype=torch.float32, device=device)
        self.t = T(sent, device=device)
        self.emo = T(emo, device=device)
        self.spk = T(spk, device=device)
        self.lengths = T(lengths, device=device)
        self.pooled = pooled
        self.h = T(h, device=device) if load_h else None

    def batch(self, idx):
        idx = torch.as_tensor(idx, device=self.x.device)
        T_b = int(self.lengths[idx].max())
        mask = torch.arange(T_b, device=self.x.device)[None] < self.lengths[idx][:, None]
        return {"h": self.h[idx, :, :T_b], "mask": mask, "x": self.x[idx], "s": self.s[idx],
                "t": self.t[idx], "emo": self.emo[idx], "spk": self.spk[idx]}
