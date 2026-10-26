"""Sanity checks for the paralinguistic channel (run: python -m pytest tests -q)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.models.para_encoder import ParaVAE, kl_per_dim, reparameterise  # noqa: E402


def test_analytic_kl_matches_monte_carlo():
    torch.manual_seed(0)
    mu, logvar = torch.randn(1, 8), torch.randn(1, 8) * 0.5
    analytic = kl_per_dim(mu, logvar).sum()
    z = mu + (0.5 * logvar).exp() * torch.randn(200_000, 8)
    log_q = (-0.5 * ((z - mu) ** 2 / logvar.exp() + logvar)).sum(-1)
    log_p = (-0.5 * z ** 2).sum(-1)
    mc = (log_q - log_p).mean()
    assert abs(mc.item() - analytic.item()) < 0.05 * max(1.0, analytic.item())


def test_kl_zero_at_prior():
    assert kl_per_dim(torch.zeros(3, 4), torch.zeros(3, 4)).abs().max() < 1e-7


def _batch(B=8, T=50, s_dim=10, x_dim=20):
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 30:] = False
    return {"h": torch.randn(B, 4, T, 768), "mask": mask, "s": torch.randn(B, s_dim),
            "t": torch.randint(0, 12, (B,)), "x": torch.randn(B, x_dim),
            "emo": torch.randint(0, 6, (B,)), "spk": torch.randint(0, 5, (B,))}


def test_padding_does_not_change_encoding():
    torch.manual_seed(0)
    m = ParaVAE(s_dim=10, x_dim=20, n_speakers=5).eval()
    b = _batch()
    mu1, _ = m.enc(b["h"], b["mask"])
    h2 = b["h"].clone()
    h2[0, :, 30:] = 99.0  # garbage in padded frames
    mu2, _ = m.enc(h2, b["mask"])
    assert torch.allclose(mu1[0], mu2[0], atol=1e-5)


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = ParaVAE(s_dim=10, x_dim=20, n_speakers=5)
    b = _batch()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    first = None
    for _ in range(300):
        loss, logs = m.loss(b, C=8.0, beta=1.0, lam_emo=1.0, lam_adv=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else logs["recon"]
    assert logs["recon"] < 0.2 * first
    assert abs(logs["kl"] - 8.0) < 2.0


def test_reparameterise_shape():
    mu = torch.zeros(4, 16)
    assert reparameterise(mu, torch.zeros(4, 16)).shape == (4, 16)
