"""Live affect path of the demo: user audio -> z_user (q_phi) -> policy -> z_agent -> output knobs.

    eng = AffectEngine("runs/vae/vib_C4/ckpt.pt")
    a = eng.read(wav16)            # {"z", "kl_nats", "probs", "emotion"}
    pol = agent_policy(a, "empathic")

One z-space serves every consumer: the LLM gets z_user through g_psi, while the voice (Kokoro
speed + style blend), TalkingHead (mood + morph intensity) and the flowavatar face (z-conditioned
CFM-DiT) get z_agent = the z-space prototype of the agent's target emotion.
"""
from __future__ import annotations

import numpy as np
import torch

from bhaavsetu.data.cremad import EMOTIONS, T_MAX
from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.features.wavlm import WavLMFeaturizer
from bhaavsetu.models.para_encoder import kl_per_dim
from bhaavsetu.train.stage1_vae import load_vae

# How the agent answers each user affect. "empathic" de-escalates negative high-arousal affect and
# mirrors positive affect; "mirror" copies the user (useful to show controllability on video).
EMPATHIC = {"angry": "neutral", "disgust": "neutral", "fear": "sad", "happy": "happy",
            "neutral": "neutral", "sad": "sad"}

# Voice policy for Kokoro (no learned TTS conditioning: Phase 2). speed, style-blend voice, alpha.
VOICE = {"neutral": (1.00, None, 0.0), "happy": (1.08, "af_bella", 0.35),
         "sad": (0.90, "af_nicole", 0.45), "angry": (1.05, "af_sarah", 0.3),
         "fear": (1.06, "af_nicole", 0.3), "disgust": (0.95, "af_sarah", 0.3)}


class AffectEngine:
    def __init__(self, vae_path, device="cuda"):
        self.device = device
        self.vae, self.ck = load_vae(vae_path, device=device)
        self.wavlm = WavLMFeaturizer(device=device, dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)
        post = all_posteriors(vae_path)
        self.protos = {e: p.to(device) for e, p in post["prototypes"].items()}
        self.d = self.ck["config"]["d"]

    @torch.no_grad()
    def read(self, wav16: np.ndarray) -> dict:
        h = torch.from_numpy(self.wavlm(wav16)[:, :T_MAX]).to(self.device)[None]  # [1, 4, T, 768]
        mask = torch.ones(1, h.shape[2], dtype=torch.bool, device=self.device)
        mu, lv = self.vae.enc(h, mask)
        probs = self.vae.emo_head(mu).softmax(-1)[0].cpu().numpy()
        return {"z": mu[0], "kl_nats": float(kl_per_dim(mu, lv).sum()),
                "probs": {e: float(p) for e, p in zip(EMOTIONS, probs)},
                "emotion": EMOTIONS[int(probs.argmax())]}

    def agent_z(self, emotion, intensity=1.0):
        """z_agent: the emotion's prototype, scaled toward the neutral prototype by intensity."""
        neu = self.protos["neutral"]
        return neu + intensity * (self.protos[emotion] - neu)


def agent_policy(affect: dict | None, policy="empathic") -> dict:
    user = affect["emotion"] if affect else "neutral"
    conf = affect["probs"][user] if affect else 0.0
    agent = user if policy == "mirror" else EMPATHIC[user]
    intensity = float(np.clip(0.4 + conf, 0.0, 1.2))
    speed, voice, alpha = VOICE[agent]
    return {"user_emotion": user, "agent_emotion": agent, "intensity": intensity,
            "tts_speed": 1.0 + (speed - 1.0) * intensity, "tts_blend": voice,
            "tts_alpha": alpha * min(intensity, 1.0)}
