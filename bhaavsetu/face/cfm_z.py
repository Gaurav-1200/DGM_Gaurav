"""z-conditioned latent flow-matching talking face (proposal blocks 4-5, revised).

Base model: flowavatar's CFM-DiT (vendored under third_party/flowavatar), a rectified-flow DiT over
face-VAE latents (B, T=8, 4, 8, 8) conditioned per frame on WavLM audio features, pose/blink and a
speaker identity (V*-tokens), trained with the velocity loss
    l_style = || v_theta(x_t, t | audio, id, z) - (x1 - x0) ||^2,   x_t = (1-t) x0 + t x1.

BhaavSetu adds the paralinguistic latent z as one more conditioning input:
    c_frame = trunk([audio, pose, blink]) + temb(t) + c_omega(z)
c_frame drives the adaLN modulation of every block and the final layer, so z reaches the whole
network. c_omega's last layer is zero-initialised: at step 0 the model is exactly the pretrained
flowavatar checkpoint. z is dropped to a learned null vector with p=0.1 during training, which
enables classifier-free guidance on z alone:
    v = v(x | audio, id, null_z) + s_z * (v(x | audio, id, z) - v(x | audio, id, null_z)).
"""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "third_party" / "flowavatar"))
from avatar.cfm import CFMDiT, build_cfm_model  # noqa: E402
from avatar.vae import FaceVAE  # noqa: E402

FLOWAVATAR_ROOT = Path(os.environ.get("FLOWAVATAR_ROOT", _REPO.parent / "flowavatar"))
CFM_CONFIG = _REPO / "third_party" / "flowavatar" / "configs" / "cfm.json"


class _TrunkPlusZ(nn.Module):
    """Wraps the per-frame conditioning trunk and adds a per-sample z term."""

    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk
        self.zterm = None

    def forward(self, x):
        c = self.trunk(x)
        return c if self.zterm is None else c + self.zterm[:, None, :].to(c.dtype)


class CFMDiTz(CFMDiT):
    def __init__(self, d_z=16, **kw):
        super().__init__(**kw)
        self.d_z = d_z
        self.null_z = nn.Parameter(torch.zeros(d_z))
        self.c_omega = nn.Sequential(nn.Linear(d_z, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim))
        nn.init.zeros_(self.c_omega[-1].weight)
        nn.init.zeros_(self.c_omega[-1].bias)
        self.cond_trunk = _TrunkPlusZ(self.cond_trunk)

    def forward(self, x, t, audio, pose, blink, speaker, pz=None, drop_z=False, **kw):
        B = x.shape[0]
        if pz is None:
            pz = self.null_z[None].expand(B, -1)
        elif isinstance(drop_z, torch.Tensor):
            pz = torch.where(drop_z.view(B, 1), self.null_z[None].expand(B, -1), pz)
        elif drop_z:
            pz = self.null_z[None].expand(B, -1)
        self.cond_trunk.zterm = self.c_omega(pz.float())
        try:
            return super().forward(x, t, audio, pose, blink, speaker, **kw)
        finally:
            self.cond_trunk.zterm = None


def load_cfg():
    return json.loads(CFM_CONFIG.read_text())


def build_z_model(d_z, base_ckpt=None, device="cuda", n_speakers=None):
    """CFMDiTz with the pretrained flowavatar weights (EMA) loaded into the base part."""
    cfg = load_cfg()
    sd = None
    if base_ckpt is not None:
        ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck["model"]
        n_speakers = sd["v_tokens"].shape[0]
    n_speakers = n_speakers or _n_speakers()
    base = build_cfm_model(cfg, n_speakers=n_speakers)
    kw = dict(latent_shape=base.latent_shape, chunk_len=base.chunk_len, dim=base.dim,
              depth=len(base.blocks), heads=cfg["model"]["heads"], mlp_hidden=cfg["model"].get("mlp_hidden", 768),
              cross_attn_every=cfg["model"].get("cross_attn_every", 2), audio_dim=cfg["conditioning"]["audio_dim"],
              pose_dim=cfg["conditioning"]["pose_dim"], blink_dim=cfg["conditioning"]["blink_dim"],
              n_speakers=n_speakers, n_v_tokens=cfg["conditioning"]["n_v_tokens"])
    model = CFMDiTz(d_z=d_z, **kw)
    if sd is not None:
        sd = {(k.replace("cond_trunk.", "cond_trunk.trunk.", 1) if k.startswith("cond_trunk.") else k): v
              for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(m.startswith(("c_omega", "null_z")) for m in missing), missing
    return model.to(device)


def _n_speakers():
    return len(json.loads((FLOWAVATAR_ROOT / "data" / "processed" / "speaker_index.json").read_text()))


def load_face_vae(device="cuda"):
    cfg = load_cfg()
    vae = FaceVAE(**cfg["model"].get("vae_kwargs", {}))
    ck = torch.load(FLOWAVATAR_ROOT / cfg["vae"]["ckpt"], map_location="cpu", weights_only=False)
    vae.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def latent_stats(device="cuda"):
    st = json.loads((FLOWAVATAR_ROOT / "checkpoints" / "cfm" / "latent_stats.json").read_text())
    return torch.tensor(st["mu"], device=device), torch.tensor(st["sd"], device=device)


@torch.no_grad()
def euler_sample_z(model, shape, audio, speaker, pz, n_steps=4, s_audio=2.0, s_z=1.0, generator=None,
                   z_init=None):
    """Euler sampler with two guidance terms: flowavatar's audio+identity CFG and CFG on z.

    v = v_uncond + s_audio * (v_null_z - v_uncond) + s_z * (v_full - v_null_z)
    s_z = 0 ignores z entirely; s_z = 1 is plain conditioning; s_z > 1 exaggerates the affect.
    """
    dev = audio.device
    B, T = shape[0], shape[1]
    pose = torch.zeros(B, T, 3, device=dev)
    blink = torch.zeros(B, T, 1, device=dev)
    x = z_init if z_init is not None else torch.randn(shape, device=dev, generator=generator)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((B,), i * dt, device=dev)
        v_full = model(x, t, audio, pose, blink, speaker, pz=pz)
        # v_noz == v_full is only a valid shortcut without audio CFG: with s_audio != 1 the z term
        # would otherwise be scaled by s_audio instead of s_z
        same = s_z == 1.0 and s_audio == 1.0
        v_noz = v_full if same else model(x, t, audio, pose, blink, speaker, pz=pz, drop_z=True)
        if s_audio != 1.0:
            v_unc = model(x, t, audio, pose, blink, speaker, pz=pz, drop_z=True, drop_audio=True,
                          drop_identity=True)
            v = v_unc + s_audio * (v_noz - v_unc) + s_z * (v_full - v_noz)
        else:
            v = v_noz + s_z * (v_full - v_noz)
        x = x + dt * v
    return x
