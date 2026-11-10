"""P2 CFM-DiT: conditional flow matching in the frozen FaceVAE latent space.

Architecture per DECISIONS D-017 (derivation in docs/p2_design.md):
  - Tokenization: one token per latent position — per frame the 4x8x8 latent is
    viewed as 64 positions x 4 channels, projected to 384-d; chunk T=8 frames ->
    sequence of 512 tokens; factorized learned pos-emb (frame x spatial).
  - Blocks: depth 8, dim 384, heads 6. Per block: adaLN-modulated self-attn ->
    adaLN-modulated cross-attn on V*-identity tokens (every other block) ->
    adaLN-modulated MLP (hidden 768). adaLN-SINGLE: one shared zero-init
    Linear(384 -> 9x384) emits (shift, scale, gate) for self/cross/mlp.
  - Conditioning: per-frame c_t = MLP(audio + pose + blink) + chunk sinusoidal
    t-emb (D-003, D-013, D-009). Identity: nn.Embedding(n_speakers, 4, 384)
    consumed via cross-attention (D-010; Q8: 4 tokens).
  - Cond-drop: independent per factor (audio / identity / pose_blink), 10% at
    train; explicit flags at eval for per-factor CFG.
  - Objective: rectified linear path x_t = (1-t) z0 + t z1, target v = z1 - z0,
    one t per chunk, uniform sampler (D-009).

The model operates on NORMALIZED latents ((z - mu) / sd); callers own the stats.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0,
                       scale: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding for t in [0, 1]; returns (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * scale * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN: x (B, T, P, D); shift/scale (B, T, 1, D) broadcast over positions."""
    return x * (1.0 + scale) + shift


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        B, S, D = x.shape
        h = self.heads
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, S, h, D // h).transpose(1, 2)
        k = k.view(B, S, h, D // h).transpose(1, 2)
        v = v.view(B, S, h, D // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, S, D))


class CrossAttention(nn.Module):
    """Queries from the latent stream, K/V from the V*-identity tokens."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_kv = nn.LayerNorm(dim, elementwise_affine=False)
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        N, h = tokens.shape[1], self.heads
        q = self.q(self.norm_q(x))
        k, v = self.kv(self.norm_kv(tokens)).chunk(2, dim=-1)
        q = q.view(B, S, h, D // h).transpose(1, 2)
        k = k.view(B, N, h, D // h).transpose(1, 2)
        v = v.view(B, N, h, D // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, S, D))


class DiTBlock(nn.Module):
    """adaLN-modulated: self-attn -> [cross-attn] -> MLP.

    mod slots (shared table, per frame): [0:3] self-attn, [3:6] cross-attn,
    [6:9] mlp — each (shift, scale, gate). Modulations are frame-granular
    (B, T, D) and broadcast over the 64 spatial positions of the frame.
    """

    def __init__(self, dim: int, heads: int, mlp_hidden: int, use_cross: bool,
                 n_pos: int):
        super().__init__()
        self.use_cross = use_cross
        self.n_pos = n_pos
        self.attn = SelfAttention(dim, heads)
        if use_cross:
            self.xattn = CrossAttention(dim, heads)
            self.norm_q4 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, dim)
        )

    def _gate_expand(self, g: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T*P, D) with P = positions per frame."""
        P = self.n_pos
        return g.unsqueeze(2).expand(-1, -1, P, -1).reshape(g.shape[0], -1,
                                                            g.shape[2])

    def forward(self, h: torch.Tensor, mod: torch.Tensor,
                v_tokens: torch.Tensor) -> torch.Tensor:
        """h: (B, T*P, D) token stream; mod: (B, T, 9, D); v_tokens: (B, N, D)."""
        B, T = mod.shape[0], mod.shape[1]
        P = self.n_pos
        sh_s, sc_s, g_s = mod[:, :, 0], mod[:, :, 1], mod[:, :, 2]
        # self-attention (pre-norm inside SelfAttention)
        hs = modulate(h.view(B, T, P, -1), sh_s.unsqueeze(2),
                      sc_s.unsqueeze(2)).view(B, T * P, -1)
        h = h + self._gate_expand(g_s) * self.attn(hs)
        if self.use_cross:
            sh_c, sc_c, g_c = mod[:, :, 3], mod[:, :, 4], mod[:, :, 5]
            h4 = h.view(B, T, P, -1)
            q = modulate(self.norm_q4(h4), sh_c.unsqueeze(2),
                         sc_c.unsqueeze(2)).view(B, T * P, -1)
            h = h + self._gate_expand(g_c) * self.xattn(q, v_tokens)
        sh_m, sc_m, g_m = mod[:, :, 6], mod[:, :, 7], mod[:, :, 8]
        h4 = h.view(B, T, P, -1)
        h = h4 + g_m.unsqueeze(2) * self.mlp(
            modulate(self.norm_mlp(h4), sh_m.unsqueeze(2), sc_m.unsqueeze(2))
        )
        return h.view(B, T * P, -1)


# --------------------------------------------------------------------------- #

class CFMDiT(nn.Module):
    """CFM-DiT over (B, T, 4, 8, 8) normalized VAE latents (D-017)."""

    def __init__(self, latent_shape=(4, 8, 8), chunk_len: int = 8,
                 dim: int = 384, depth: int = 8, heads: int = 6,
                 mlp_hidden: int = 768, cross_attn_every: int = 2,
                 audio_dim: int = 768, pose_dim: int = 3, blink_dim: int = 1,
                 n_speakers: int = 124, n_v_tokens: int = 4):
        super().__init__()
        self.latent_shape = tuple(latent_shape)
        self.chunk_len = T = chunk_len
        self.dim = dim
        self.n_v_tokens = n_v_tokens
        C, H, W = self.latent_shape
        n_pos = H * W                       # 64 latent positions per frame
        self.n_pos = n_pos

        # tokenization: one token per latent position; each position carries the
        # C=4 channel values (4x8x8 = 256 values per frame, D-004/D-017)
        self.in_proj = nn.Linear(C, dim)
        self.pos_frame = nn.Parameter(torch.zeros(T, dim))
        self.pos_space = nn.Parameter(torch.zeros(n_pos, dim))
        nn.init.normal_(self.pos_frame, std=0.02)
        nn.init.normal_(self.pos_space, std=0.02)

        # conditioning: audio+pose+blink -> per-frame cond vector (+ t-emb)
        self.null_audio = nn.Parameter(torch.zeros(audio_dim))
        cond_in = audio_dim + pose_dim + blink_dim
        self.cond_trunk = nn.Sequential(
            nn.Linear(cond_in, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        # adaLN-single: shared zero-init modulation table, 9 slots (D-017)
        self.adaLN = nn.Linear(dim, 9 * dim)
        nn.init.zeros_(self.adaLN.weight)
        nn.init.zeros_(self.adaLN.bias)

        # identity: V*-tokens per speaker + learned null set (D-010)
        self.v_tokens = nn.Parameter(torch.empty(n_speakers, n_v_tokens, dim))
        self.null_v_tokens = nn.Parameter(torch.zeros(n_v_tokens, dim))
        nn.init.normal_(self.v_tokens, std=0.02)
        nn.init.normal_(self.null_v_tokens, std=0.02)

        # blocks: cross-attn on every `cross_attn_every`-th block (4 total)
        self.blocks = nn.ModuleList([
            DiTBlock(dim, heads, mlp_hidden,
                     use_cross=(i % cross_attn_every == 0), n_pos=n_pos)
            for i in range(depth)
        ])

        # final layer: own zero-init modulation + Linear back to 256
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_mod = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.final_mod.weight)
        nn.init.zeros_(self.final_mod.bias)
        self.out_proj = nn.Linear(dim, C)


    def forward(self, z, t, audio, pose, blink, speaker,
                drop_audio: bool = False, drop_identity: bool = False,
                drop_pose_blink: bool = False) -> torch.Tensor:
        """Predict the rectified-flow velocity v(z_t, t, cond).

        z: (B, T, C, H, W) normalized latent at time t; t: (B,) in [0, 1];
        audio: (B, T, A); pose: (B, T, 3); blink: (B, T, 1); speaker: (B,).
        drop_*: True (scalar) -> replace that factor by its learned null for
        the whole batch; (B,) bool tensor -> per-sample drop (train-time 10%
        per-factor masks, D-010). Returns v_pred with the same shape as z.
        """
        B, T = z.shape[0], z.shape[1]
        D = self.dim
        # 1) tokens: (B, T, C, H, W) -> (B, T, 64, D)
        x = z.permute(0, 1, 3, 4, 2).reshape(B, T, self.n_pos, -1)
        x = self.in_proj(x) + self.pos_frame[None, :, None] \
            + self.pos_space[None, None]

        # 2) per-frame conditioning (+ chunk-level t-emb)
        if isinstance(drop_audio, torch.Tensor):
            null_a = self.null_audio.view(1, 1, -1).to(audio.dtype)
            audio = torch.where(drop_audio.view(B, 1, 1).to(audio.device),
                                null_a.expand_as(audio), audio)
        elif drop_audio:
            audio = self.null_audio.view(1, 1, -1).to(audio).expand_as(audio)
        if isinstance(drop_pose_blink, torch.Tensor):
            pb = drop_pose_blink.view(B, 1, 1).to(pose.device)
            pose = torch.where(pb, torch.zeros_like(pose), pose)
            blink = torch.where(pb, torch.zeros_like(blink), blink)
        elif drop_pose_blink:
            pose = torch.zeros_like(pose)
            blink = torch.zeros_like(blink)
        c = self.cond_trunk(torch.cat([audio, pose, blink], dim=-1))
        c = c + timestep_embedding(t, D)[:, None, :]
        mod = self.adaLN(c).view(B, T, 9, D)

        # 3) identity tokens
        v_tok = self.v_tokens[speaker] if not torch.is_tensor(speaker) \
            else self.v_tokens[speaker.long()]
        if isinstance(drop_identity, torch.Tensor):
            null_v = self.null_v_tokens[None].to(v_tok.dtype)
            v_tok = torch.where(drop_identity.view(B, 1, 1).to(v_tok.device),
                                null_v.expand_as(v_tok), v_tok)
        elif drop_identity:
            v_tok = self.null_v_tokens[None].expand(B, -1, -1)

        # 4) blocks (self-attn spans all T*P tokens; modulation per frame)
        h = x.reshape(B, T * self.n_pos, D)
        for blk in self.blocks:
            h = blk(h, mod, v_tok)

        # 5) untokenize: (B, T, 64, 256) -> (B, T, C, H, W)
        shift, scale = self.final_mod(c).chunk(2, dim=-1)
        h4 = h.view(B, T, self.n_pos, D)
        h4 = modulate(h4, shift.unsqueeze(2), scale.unsqueeze(2))
        v = self.out_proj(self.norm_out(h4))
        C, Hh, Ww = self.latent_shape
        return v.view(B, T, Hh, Ww, C).permute(0, 1, 4, 2, 3)



# --------------------------------------------------------------------------- #
# CFM objective (D-009: rectified linear path, one t per chunk)
# --------------------------------------------------------------------------- #

def sample_t(batch: int, device, generator: torch.Generator | None = None):
    """Uniform timestep in [0, 1), one scalar per chunk."""
    if generator is not None:
        return torch.rand(batch, device=device, generator=generator)
    return torch.rand(batch, device=device)


def cfm_path(z1: torch.Tensor, z0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = (1-t) z0 + t z1 with t broadcast per chunk: (B,) -> (B,1,1,1,1)."""
    tb = t.view(-1, 1, 1, 1, 1).to(z1.dtype)
    return (1.0 - tb) * z0 + tb * z1


def cfm_target(z1: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
    """Rectified-flow velocity target v = z1 - z0 (constant along the path)."""
    return z1 - z0


def velocity_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(v_pred, v_target)


def sample_drop_masks(batch: int, p_audio: float, p_identity: float,
                      p_pose_blink: float, device,
                      generator: torch.Generator | None = None) -> dict:
    """Independent per-factor cond-drop masks (D-010: separate drop/CFG)."""
    def _draw(p):
        if p <= 0.0:
            return torch.zeros(batch, dtype=torch.bool, device=device)
        if generator is not None:
            return torch.rand(batch, device=device, generator=generator) < p
        return torch.rand(batch, device=device) < p
    return {"audio": _draw(p_audio), "identity": _draw(p_identity),
            "pose_blink": _draw(p_pose_blink)}


# --------------------------------------------------------------------------- #
# sampling (D-009: Euler 1-4 steps; D-010: per-factor CFG)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def euler_sample(model: CFMDiT, shape, audio, pose, blink, speaker,
                 n_steps: int = 4, cfg_scale: float = 1.0,
                 cfg_audio: bool = True, cfg_identity: bool = True,
                 drop_pose_blink: bool = False,
                 generator: torch.Generator | None = None,
                 device=None, z_init: torch.Tensor | None = None,
                 cond_drop_identity: bool = False) -> torch.Tensor:
    """Euler-integrate the learned velocity field; returns normalized z1.

    shape: (B, T, C, H, W). CFG: two passes (full cond vs audio-null +
    identity-null; pose/blink kept real), v = v_u + s (v_c - v_u). Per-factor
    guidance is available by dropping one factor at a time. z_init: optional
    starting noise (else randn from `generator`). cond_drop_identity: also drop
    identity in the *conditional* pass (identity-dropped generation — HI
    zero-shot flavor (a) of D-019).
    """
    if device is None:
        device = audio.device
    if z_init is not None:
        z = z_init.to(device)
    else:
        z = torch.randn(shape, device=device, generator=generator)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((shape[0],), i * dt, device=device)
        v_c = model(z, t, audio, pose, blink, speaker,
                    drop_identity=cond_drop_identity)
        if cfg_scale != 1.0 and (cfg_audio or cfg_identity):
            v_u = model(z, t, audio, pose, blink, speaker,
                        drop_audio=cfg_audio, drop_identity=cfg_identity,
                        drop_pose_blink=drop_pose_blink)
            v = v_u + cfg_scale * (v_c - v_u)
        else:
            v = v_c
        z = z + dt * v
    return z


def stitch_chunks(chunks: list, overlap: int) -> torch.Tensor:
    """Blend consecutive (T, C, H, W) chunks with a linear ramp over `overlap`
    frames (D-005). Returns (L, C, H, W)."""
    if not chunks:
        raise ValueError("no chunks")
    if overlap <= 0:
        return torch.cat(list(chunks), dim=0)
    out = chunks[0]
    for nxt in chunks[1:]:
        ov = min(overlap, out.shape[0], nxt.shape[0])
        w = torch.linspace(0.0, 1.0, ov + 2)[1:-1].view(-1, 1, 1, 1)
        blended = (1.0 - w) * out[-ov:] + w * nxt[:ov]
        out = torch.cat([out[:-ov], blended, nxt[ov:]], dim=0)
    return out


# --------------------------------------------------------------------------- #
# builder
# --------------------------------------------------------------------------- #

def build_cfm_model(cfg: dict, n_speakers: int) -> CFMDiT:
    """CFMDiT from configs/cfm.json (model + conditioning sections)."""
    m, cond = cfg["model"], cfg["conditioning"]
    return CFMDiT(
        latent_shape=tuple(m["latent_shape"]),
        chunk_len=m["chunk_len"],
        dim=m["dim"], depth=m["depth"], heads=m["heads"],
        mlp_hidden=m.get("mlp_hidden", 768),
        cross_attn_every=m.get("cross_attn_every", 2),
        audio_dim=cond["audio_dim"], pose_dim=cond["pose_dim"],
        blink_dim=cond["blink_dim"],
        n_speakers=n_speakers, n_v_tokens=cond["n_v_tokens"],
    )

