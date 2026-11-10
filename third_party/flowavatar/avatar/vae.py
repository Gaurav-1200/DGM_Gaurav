"""P1 face VAE (SPEC §6 P1; DECISIONS D-004).

Convolutional VAE on 64x64 RGB mouth crops:
    3x64x64 -> latents 4x8x8 (256-d, D-004) -> 3x64x64 reconstruction.

Loss = lip-weighted L1 + LPIPS + KL. The lip-region weight is a fixed Gaussian
centered near the lips (y~40, x=32 on the 64x64 crop) so reconstruction detail
is concentrated where articulation matters (D-016).

Deterministic PSNR evaluation uses the posterior mean (mu), no sampling.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_C = 4   # latent channels: 4 x 8 x 8 = 256-d (D-004)
IMG_SIZE = 64
N_LEVELS = 3   # 64 -> 32 -> 16 -> 8


class ResBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int | None = None):
        super().__init__()
        ch_out = ch_out or ch_in
        self.norm1 = nn.GroupNorm(min(8, ch_in), ch_in)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, ch_out), ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.skip = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 64,
                 ch_mult=(1, 2, 4), latent_c: int = LATENT_C):
        super().__init__()
        chans = [base * m for m in ch_mult]
        self.conv_in = nn.Conv2d(in_ch, chans[0], 3, padding=1)
        blocks, downs, cur = [], [], chans[0]
        for ch in chans:
            blocks.append(ResBlock(cur, ch))
            downs.append(nn.Conv2d(ch, ch, 4, stride=2, padding=1))
            cur = ch
        self.blocks = nn.ModuleList(blocks)
        self.downs = nn.ModuleList(downs)
        self.mid = ResBlock(chans[-1], chans[-1])
        self.norm_out = nn.GroupNorm(min(8, chans[-1]), chans[-1])
        self.conv_out = nn.Conv2d(chans[-1], 2 * latent_c, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for blk, down in zip(self.blocks, self.downs):
            h = down(blk(h))
        h = self.mid(h)
        mu, logvar = self.conv_out(F.silu(self.norm_out(h))).chunk(2, dim=1)
        return mu, torch.clamp(logvar, -8.0, 8.0)


class Decoder(nn.Module):
    def __init__(self, out_ch: int = 3, base: int = 64,
                 ch_mult=(1, 2, 4), latent_c: int = LATENT_C):
        super().__init__()
        chans = [base * m for m in ch_mult]
        self.conv_in = nn.Conv2d(latent_c, chans[-1], 3, padding=1)
        self.mid = ResBlock(chans[-1], chans[-1])
        blocks, ups, cur = [], [], chans[-1]
        for ch in reversed(chans):
            blocks.append(ResBlock(cur, ch))
            ups.append(nn.Upsample(scale_factor=2, mode="nearest"))
            ups.append(nn.Conv2d(ch, ch, 3, padding=1))
            cur = ch
        self.blocks = nn.ModuleList(blocks)
        self.ups = nn.ModuleList(ups)
        self.norm_out = nn.GroupNorm(min(8, cur), cur)
        self.conv_out = nn.Conv2d(cur, out_ch, 3, padding=1)

    def forward(self, z):
        h = self.mid(self.conv_in(z))
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            h = self.ups[2 * i](h)
            h = self.ups[2 * i + 1](h)
        return self.conv_out(F.silu(self.norm_out(h)))


class FaceVAE(nn.Module):
    """3x64x64 -> 4x8x8 latents (256-d) -> 3x64x64."""

    def __init__(self, base_channels: int = 64, ch_mult=(1, 2, 4),
                 latent_c: int = LATENT_C, img_size: int = IMG_SIZE):
        super().__init__()
        self.img_size = img_size
        self.latent_c = latent_c
        side = img_size >> len(ch_mult)
        self.latent_shape = (latent_c, side, side)
        self.encoder = Encoder(3, base_channels, ch_mult, latent_c)
        self.decoder = Decoder(3, base_channels, ch_mult, latent_c)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    @staticmethod
    def sample(mu, logvar):
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def forward(self, x, sample: bool = True):
        mu, logvar = self.encode(x)
        z = self.sample(mu, logvar) if sample else mu
        return {"x_rec": self.decode(z), "z": z, "mu": mu, "logvar": logvar}


def lip_weight_mask(img_size: int = IMG_SIZE, cy: float = 40.0, cx: float = 32.0,
                    sigma: float = 8.0, boost: float = 4.0):
    """(1,1,H,W) recon weight: 1.0 base, `boost` at the lip center (y=cy, x=cx)."""
    ys = torch.arange(img_size, dtype=torch.float32).view(-1, 1)
    xs = torch.arange(img_size, dtype=torch.float32).view(1, -1)
    g = torch.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2.0 * sigma * sigma)))
    w = 1.0 + (boost - 1.0) * g
    return w.view(1, 1, img_size, img_size)


def build_lpips(net: str = "alex", device: str = "cpu"):
    """Frozen LPIPS perceptual metric (inputs in [-1, 1])."""
    import lpips  # deferred: keeps CPU unit tests dependency-light

    m = lpips.LPIPS(net=net)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device).eval()


def vae_losses(out: dict, x, lpips_fn=None, lip_mask=None,
               l1_weight: float = 1.0, kl_weight: float = 1e-4,
               lpips_weight: float = 1.0) -> dict:
    """L1 (lip-weighted) + KL + LPIPS. Gradients flow through 'total'."""
    x = x.float()
    x_rec = out["x_rec"].float()
    mu = out["mu"].float()
    logvar = out["logvar"].float()
    w = lip_mask if lip_mask is not None else torch.ones_like(x[:, :1])
    l1 = (w * (x_rec - x).abs()).mean()
    kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=[1, 2, 3]).mean()
    if lpips_fn is not None:
        lp = lpips_fn(x_rec.clamp(-1.0, 1.0), x.clamp(-1.0, 1.0)).mean()
    else:
        lp = torch.zeros((), device=x.device)
    total = l1_weight * l1 + kl_weight * kl + lpips_weight * lp
    return {"total": total, "l1": l1.detach(), "kl": kl.detach(), "lpips": lp.detach()}


def mse_to_psnr(mse: float, max_val: float = 2.0) -> float:
    """PSNR for tensors in [-1, 1] (max_val=2); scale-invariant vs [0, 255]."""
    return 99.0 if mse < 1e-12 else 10.0 * math.log10(max_val * max_val / max(mse, 1e-12))


def psnr(a, b, max_val: float = 2.0) -> float:
    return mse_to_psnr(torch.mean((a - b) ** 2).item(), max_val)
