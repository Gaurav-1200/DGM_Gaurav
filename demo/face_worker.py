"""z-conditioned flowavatar lip/face worker for the demo (BhaavSetu stage-3 model).

Same streaming contract as flowavatar's AvatarWorker (T=8 windows, stride 4, 25 fps 64x64 mouth
crops, on_chunk(start, uint8 RGB frames)), but sampling uses euler_sample_z with the agent's
affect code z_agent and a z-guidance scale s_z. Falls back to the base flowavatar checkpoint
(zero-init c_omega, i.e. z has no effect) when no stage-3 checkpoint is available.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch

from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT, build_z_model, euler_sample_z, latent_stats, load_face_vae
from bhaavsetu.train.stage3_face import load_face_model

PORTRAIT_SPK = 0  # CREMA-D actor 1001 == the portrait identity in flowavatar's speaker index


class ZFaceWorker:
    def __init__(self, ckpt=None, d_z=16, device="cuda", T=8, overlap=4, steps=4, s_audio=2.0, s_z=1.5):
        from avatar.audio_features import WavLMExtractor  # vendored flowavatar (on sys.path via cfm_z)

        self.device, self.T, self.overlap = device, T, overlap
        self.steps, self.s_audio, self.s_z = steps, s_audio, s_z
        self.protos = None
        if ckpt and Path(ckpt).exists():
            self.model, ck = load_face_model(ckpt, device)
            self.name = Path(ckpt).parent.name
            if ck["config"].get("reflow"):  # guidance is distilled into a reflow student: 1 pass per step
                self.s_audio, self.s_z = 1.0, 1.0
            if ck.get("vae"):  # z prototypes from the q_phi this face was trained with (may differ from the bridge's)
                from bhaavsetu.data.posteriors import all_posteriors
                self.protos = {e: p.to(device) for e, p in all_posteriors(ck["vae"])["prototypes"].items()}
        else:
            self.model = build_z_model(d_z, FLOWAVATAR_ROOT / "checkpoints" / "cfm" / "best.pt", device).eval()
            self.name = "flowavatar_base"
        self.vae = load_face_vae(device)
        self.mu, self.sd = latent_stats(device)
        self.wavlm = WavLMExtractor(str(FLOWAVATAR_ROOT / "checkpoints" / "wavlm-base-plus"), device=device)
        self.lock = threading.Lock()

    def features(self, wav, sr):
        import librosa

        wav25 = wav if sr == 25000 else librosa.resample(np.asarray(wav, np.float32), orig_sr=sr, target_sr=25000)
        n = max(int(round(len(wav25) / 1000.0)), self.T)
        wav25 = np.pad(wav25, (0, max(0, n * 1000 - len(wav25))))[: n * 1000]
        return self.wavlm.extract(wav25, n), n

    @torch.no_grad()
    def agent_z(self, emotion, intensity=1.0):
        """z_agent in this face model's own z space: the emotion prototype, scaled from neutral by intensity."""
        if self.protos is None:
            return None
        neu = self.protos["neutral"]
        return neu + intensity * (self.protos[emotion] - neu)

    def generate(self, wav, sr, on_chunk, z=None, steps=None, seed=1234, should_stop=None):
        """Audio (+ z_agent) -> 25 fps frames streamed via on_chunk(start, frames). Returns n frames."""
        steps = steps or self.steps
        with self.lock:
            feats, n = self.features(wav, sr)
            g = torch.Generator(device=self.device).manual_seed(seed)
            stride = self.T - self.overlap
            starts = list(range(0, max(n - self.T, 0) + 1, stride)) or [0]
            if starts[-1] + self.T < n:
                starts.append(max(n - self.T, 0))
            spk = torch.tensor([PORTRAIT_SPK], device=self.device)
            pz = None if z is None else z.view(1, -1).to(self.device)
            for s in starts:
                if should_stop and should_stop():
                    break
                a = torch.from_numpy(feats[s: s + self.T].astype(np.float32))
                if a.shape[0] < self.T:
                    a = torch.cat([a, torch.zeros(self.T - a.shape[0], a.shape[1])])
                lat = euler_sample_z(self.model, (1, self.T, 4, 8, 8), a[None].to(self.device), spk, pz,
                                     n_steps=steps, s_audio=self.s_audio, s_z=self.s_z if pz is not None else 1.0,
                                     generator=g)[0]
                lat = lat * self.sd + self.mu
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = self.vae.decode(lat).clamp(-1, 1)
                frames = ((x.float().permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                on_chunk(s, frames)
            return n


def portrait_info():
    import json

    meta = FLOWAVATAR_ROOT / "assets" / "server_portrait.json"
    try:
        m = json.loads(meta.read_text())
        return {"url": "/portrait", "x0": m["x0"], "y0": m["y0"], "side": m["side"], "w": m["w"], "h": m["h"]}
    except Exception:  # noqa: BLE001
        return None


PORTRAIT_PNG = os.path.join(FLOWAVATAR_ROOT, "assets", "server_portrait.png")
