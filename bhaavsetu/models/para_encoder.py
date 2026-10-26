"""Paralinguistic channel: encoder q_phi(z | h), decoder p_theta(x | z, s, t), capacity loss.

    h : WavLM layers [B, L, T, 768] (+ frame mask)          -- "how it sounded"
    z : d-dim Gaussian latent, prior N(0, I)                 -- the BhaavSetu channel
    s : neutral reference of the same speaker [B, S]         -- "who" (given to the decoder)
    t : sentence id                                          -- "what" (given to the decoder)
    x : standardised utterance-level target [B, X]           -- prosody vector + pooled WavLM

Because the decoder already receives who (s) and what (t), the cheapest way to lower the
reconstruction error is to spend z's nats on *how*: emotion, arousal, emphasis.

Rate is KL(q_phi(z|h) || N(0,I)) in nats per utterance, summed over dims (never averaged).
Capacity control (Burgess et al. 2018): loss = recon + beta * |KL - C|.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveStatsPool(nn.Module):
    """Masked attention-weighted mean and std over frames: [B, T, D] -> [B, 2D]."""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        logits = self.attn(x).squeeze(-1).masked_fill(~mask, -1e4)
        w = logits.softmax(dim=-1).unsqueeze(-1)
        mean = (w * x).sum(1)
        var = (w * (x - mean.unsqueeze(1)) ** 2).sum(1)
        return torch.cat([mean, var.clamp_min(1e-6).sqrt()], dim=-1)


class ParaEncoder(nn.Module):
    """q_phi(z | h): learned layer mix -> frame projection -> attentive stats -> (mu, logvar)."""

    def __init__(self, n_layers=4, in_dim=768, hid=256, d=16):
        super().__init__()
        self.d = d
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.GELU())
        self.pool = AttentiveStatsPool(hid)
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.LayerNorm(hid), nn.Linear(hid, 2 * d))

    def forward(self, h, mask):
        w = self.layer_logits.softmax(0).view(1, -1, 1, 1).to(h.dtype)
        x = self.proj((w * h).sum(1).float())
        mu, logvar = self.head(self.pool(x, mask)).chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 5.0)


def kl_per_dim(mu, logvar):
    """Analytic KL(N(mu, sigma^2) || N(0, 1)) per dimension, in nats: [B, d]."""
    return 0.5 * (logvar.exp() + mu.pow(2) - 1.0 - logvar)


def reparameterise(mu, logvar):
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)


class ParaDecoder(nn.Module):
    """p_theta(x | z, s, t): unit-variance Gaussian on the standardised target."""

    def __init__(self, d, s_dim, x_dim, n_sent=12, hid=512, use_s=True):
        super().__init__()
        self.use_s = use_s
        self.t_emb = nn.Embedding(n_sent, 32)
        in_dim = d + 32 + (s_dim if use_s else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, x_dim)
        )

    def forward(self, z, s, t):
        parts = [z, self.t_emb(t)] + ([s] if self.use_s else [])
        return self.net(torch.cat(parts, dim=-1))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam=1.0):
    return _GradReverse.apply(x, lam)


class ParaVAE(nn.Module):
    """Encoder + decoder + optional heads (VIB emotion head, adversarial speaker head)."""

    def __init__(self, s_dim, x_dim, d=16, n_layers=4, n_emotions=6, n_speakers=0, use_s=True,
                 x_weights=None):
        super().__init__()
        self.enc = ParaEncoder(n_layers=n_layers, d=d)
        self.dec = ParaDecoder(d, s_dim, x_dim, use_s=use_s)
        self.emo_head = nn.Linear(d, n_emotions)
        self.spk_head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, n_speakers)) if n_speakers else None
        w = torch.ones(x_dim) if x_weights is None else torch.as_tensor(x_weights, dtype=torch.float32)
        self.register_buffer("x_weights", w)

    def forward(self, h, mask, s, t):
        mu, logvar = self.enc(h, mask)
        z = reparameterise(mu, logvar) if self.training else mu
        return z, mu, logvar, self.dec(z, s, t)

    def recon_nll(self, x_hat, x):
        """Weighted unit-variance Gaussian NLL (constant dropped), summed over dims: [B]."""
        return 0.5 * ((x_hat - x) ** 2 * self.x_weights).sum(-1)

    def loss(self, batch, C, beta=50.0, lam_emo=0.0, lam_adv=0.0):
        z, mu, logvar, x_hat = self(batch["h"], batch["mask"], batch["s"], batch["t"])
        kl_d = kl_per_dim(mu, logvar)
        kl = kl_d.sum(-1)  # nats per utterance
        recon = self.recon_nll(x_hat, batch["x"])
        loss = recon.mean() + beta * (kl.mean() - C).abs()
        logs = {"recon": recon.mean().item(), "kl": kl.mean().item(),
                "active": (kl_d.mean(0) > 0.01).sum().item()}
        if lam_emo > 0:
            ce = F.cross_entropy(self.emo_head(z), batch["emo"])
            loss = loss + lam_emo * ce
            logs["ce_emo"] = ce.item()
        if lam_adv > 0 and self.spk_head is not None:
            ce_spk = F.cross_entropy(self.spk_head(grad_reverse(z, 1.0)), batch["spk"])
            loss = loss + lam_adv * ce_spk
            logs["ce_spk_adv"] = ce_spk.item()
        logs["loss"] = loss.item()
        return loss, logs


def nats_to_bits(n):
    return n / math.log(2)
