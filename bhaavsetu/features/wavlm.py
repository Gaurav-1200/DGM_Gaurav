"""Frozen WavLM-base-plus features h for the paralinguistic encoder q_phi.

The same extractor is used offline (feature caching) and online (live demo), so the encoder
sees identical inputs in training and serving. Input is 16 kHz mono float32 in [-1, 1]; the
checkpoint has do_normalize=False, so the waveform is passed through unchanged.

Layers: hidden_states has 13 entries (0 = CNN output, 1..12 = transformer layers). We keep
transformer layers 3, 6, 9, 12 at 50 Hz; q_phi learns a softmax weighting over them.
Layer 12 (last_hidden_state) is also what the flowavatar face model is conditioned on.
"""
import os
from pathlib import Path

import numpy as np
import torch

LAYERS = (3, 6, 9, 12)
DIM = 768
SR = 16000

_DEFAULT = Path(__file__).resolve().parents[3] / "flowavatar" / "checkpoints" / "wavlm-base-plus"
WAVLM_DIR = os.environ.get("WAVLM_DIR", str(_DEFAULT) if _DEFAULT.exists() else "microsoft/wavlm-base-plus")


class WavLMFeaturizer:
    def __init__(self, ckpt=WAVLM_DIR, device="cuda", dtype=torch.float16):
        from transformers import WavLMModel

        self.device, self.dtype = device, dtype
        self.model = WavLMModel.from_pretrained(ckpt).to(device=device, dtype=dtype).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, wav16: np.ndarray) -> np.ndarray:
        """wav16: [N] float32 -> [len(LAYERS), T, 768] float16 numpy (T at 50 Hz)."""
        x = torch.from_numpy(np.ascontiguousarray(wav16, dtype=np.float32))
        x = x.to(self.device, self.dtype).unsqueeze(0)
        hs = self.model(x, output_hidden_states=True).hidden_states
        out = torch.stack([hs[i][0] for i in LAYERS])  # [L, T, 768]
        return out.to(torch.float16).cpu().numpy()
