"""RQ1: rate-distortion and speaker-leakage evaluation of every trained VAE.

    python -m bhaavsetu.eval.rd_curve                 # all runs under runs/vae
    python -m bhaavsetu.eval.rd_curve --runs unsup_C8 vib_C8

For each run, on the speaker-disjoint *test* split:
  rate        mean KL(q(z|h) || N(0,I)) in nats; active dims (mean KL_i > 0.01)
  distortion  decoder NLL with z = mu; prosody-block MSE
  emo_acc     6-way linear probe on mu (fit on train speakers, scored on unseen test speakers)
  spk_acc     9-way speaker-ID probe on mu *within* the test speakers (fit on 8 sentences,
              scored on the other 4); chance = 1/9. Low = little identity leaks into z.
  cos gaps    mean cosine(mu_i, mu_j): same-emotion minus different-emotion pairs (want high), and
              same-speaker minus different-speaker pairs (want ~0). This is the proposal's
              "cosine similarity" leakage check.
Reference rows: raw pooled WavLM-L9 features, the 74-d prosody vector, and chance (= text only).

Writes runs/rd/summary.csv (+ per-run json) and reports/figures/rd_*.png.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bhaavsetu.data.cremad import CremadSplit
from bhaavsetu.features.prosody import PROSODY_DIM
from bhaavsetu.models.para_encoder import kl_per_dim
from bhaavsetu.train.stage1_vae import load_vae

OUT = Path("runs/rd")
FIG = Path("reports/figures")
HELD_SENTS = (8, 9, 10, 11)  # sentence ids held out for the within-test speaker probe


@torch.no_grad()
def encode(model, data, bs=256):
    mus, kls, recon, pros = [], [], [], []
    for i in range(0, data.n, bs):
        b = data.batch(range(i, min(i + bs, data.n)))
        mu, logvar = model.enc(b["h"], b["mask"])
        x_hat = model.dec(mu, b["s"], b["t"])
        mus.append(mu)
        kls.append(kl_per_dim(mu, logvar))
        recon.append(model.recon_nll(x_hat, b["x"]))
        pros.append(((x_hat - b["x"])[:, :PROSODY_DIM] ** 2).mean(-1))
    cat = lambda xs: torch.cat(xs).cpu().numpy()  # noqa: E731
    return cat(mus), cat(kls), cat(recon), cat(pros)


def probe(train_x, train_y, test_x, test_y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    clf.fit(train_x, train_y)
    pred = clf.predict(test_x)
    return float((pred == test_y).mean()), float(f1_score(test_y, pred, average="macro")), clf


def speaker_probe(feats, data):
    t = data.t.cpu().numpy()
    spk = data.spk.cpu().numpy()
    held = np.isin(t, HELD_SENTS)
    acc, _, _ = probe(feats[~held], spk[~held], feats[held], spk[held])
    return acc


def cosine_gaps(feats, emo, spk, n_pairs=200_000, seed=0):
    rng = np.random.default_rng(seed)
    f = feats - feats.mean(0)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    i, j = rng.integers(0, len(f), n_pairs), rng.integers(0, len(f), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    cos = (f[i] * f[j]).sum(1)
    same_e, same_s = emo[i] == emo[j], spk[i] == spk[j]
    emo_gap = cos[same_e & ~same_s].mean() - cos[~same_e & ~same_s].mean()
    spk_gap = cos[same_s & ~same_e].mean() - cos[~same_s & ~same_e].mean()
    return float(emo_gap), float(spk_gap)


def reference_rows(train, test):
    rows = []
    emo_tr, emo_te = train.emo.cpu().numpy(), test.emo.cpu().numpy()
    spk_te = test.spk.cpu().numpy()
    for name, ftr, fte in (
        ("ref_wavlm_L9", train.pooled, test.pooled),
        ("ref_prosody", train.x[:, :PROSODY_DIM].cpu().numpy(), test.x[:, :PROSODY_DIM].cpu().numpy()),
    ):
        acc, f1, _ = probe(ftr, emo_tr, fte, emo_te)
        eg, sg = cosine_gaps(fte, emo_te, spk_te)
        rows.append({"name": name, "family": "reference", "C": "", "rate": "", "emo_acc": acc,
                     "emo_f1": f1, "spk_acc": speaker_probe(fte, test), "emo_cos_gap": eg,
                     "spk_cos_gap": sg})
    majority = np.bincount(emo_tr).argmax()
    rows.append({"name": "text_only", "family": "reference", "C": 0.0, "rate": 0.0,
                 "emo_acc": float((emo_te == majority).mean()), "emo_f1": "", "spk_acc": 1 / 9,
                 "emo_cos_gap": 0.0, "spk_cos_gap": 0.0})
    return rows


def eval_run(run_dir, train, test):
    model, ck = load_vae(run_dir / "ckpt.pt", device=train.x.device)
    cfg = ck["config"]
    mu_tr, _, _, _ = encode(model, train)
    mu_te, kl_te, recon_te, pros_te = encode(model, test)
    emo_tr, emo_te = train.emo.cpu().numpy(), test.emo.cpu().numpy()
    acc, f1, clf = probe(mu_tr, emo_tr, mu_te, emo_te)
    eg, sg = cosine_gaps(mu_te, emo_te, test.spk.cpu().numpy())
    fam = run_dir.name.split("_")[0]
    row = {"name": run_dir.name, "family": fam, "C": cfg["C"], "seed": cfg["seed"],
           "rate": float(kl_te.sum(1).mean()), "active": int((kl_te.mean(0) > 0.01).sum()),
           "recon": float(recon_te.mean()), "prosody_mse": float(pros_te.mean()),
           "emo_acc": acc, "emo_f1": f1, "spk_acc": speaker_probe(mu_te, test),
           "emo_cos_gap": eg, "spk_cos_gap": sg}
    if cfg["lam_emo"] > 0:
        with torch.no_grad():
            head = model.emo_head(torch.as_tensor(mu_te, device=train.x.device)).argmax(-1).cpu().numpy()
        row["emo_head_acc"] = float((head == emo_te).mean())
    return row


FIELDS = ["name", "family", "C", "seed", "rate", "active", "recon", "prosody_mse", "emo_acc",
          "emo_f1", "emo_head_acc", "spk_acc", "emo_cos_gap", "spk_cos_gap"]


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    ref = {r["name"]: r for r in rows if r["family"] == "reference"}
    fams = {"unsup": ("β-VAE (unsupervised)", "#1f6fb4"), "vib": ("β-VAE + emotion VIB", "#d9534f"),
            "nos": ("no speaker ref s", "#8c8c8c"), "adv": ("+ GRL speaker adversary", "#5cb85c")}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for fam, (label, col) in fams.items():
        rs = sorted([r for r in rows if r["family"] == fam and r.get("seed", 0) == 0], key=lambda r: r["rate"])
        if not rs:
            continue
        x = [max(r["rate"], 1e-2) for r in rs]
        style = dict(marker="o", color=col, label=label, lw=2 if fam in ("unsup", "vib") else 1,
                     ls="-" if fam in ("unsup", "vib") else ":")
        axes[0].plot(x, [r["emo_acc"] for r in rs], **style)
        axes[1].plot(x, [r["spk_acc"] for r in rs], **style)
        axes[2].plot(x, [r["prosody_mse"] for r in rs], **style)
        for fam_seed in ("unsup", "vib"):  # seed error bars
            if fam != fam_seed:
                continue
            for C in (2.0, 8.0):
                grp = [r for r in rows if r["family"] == fam and float(r["C"]) == C]
                if len(grp) > 1:
                    axes[0].errorbar(np.mean([g["rate"] for g in grp]), np.mean([g["emo_acc"] for g in grp]),
                                     yerr=np.std([g["emo_acc"] for g in grp]), color=col, capsize=4)
    for ax, key, title in ((axes[0], "emo_acc", "Emotion probe accuracy (unseen speakers)"),
                           (axes[1], "spk_acc", "Speaker-ID probe accuracy (leakage, ↓)")):
        ax.axhline(ref["ref_wavlm_L9"][key], color="k", ls="--", lw=1, label="raw WavLM-L9 (∞ rate)")
        ax.axhline(ref["ref_prosody"][key], color="#e69f00", ls="--", lw=1, label="74-d prosody vector")
        ax.axhline(ref["text_only"][key], color="#999", ls="-.", lw=1, label="text only (R=0) / chance")
        ax.set_title(title, fontsize=10)
    uv = Path("runs/probe/ultravox.json")
    if uv.exists():  # RQ2 reference: emotion is linearly present in Ultravox's own audio tokens
        u = json.loads(uv.read_text())
        axes[0].axhline(u["whisper"]["emo_acc"], color="#7b3fb0", ls="--", lw=1, label="Ultravox audio tower (1280-d)")
        axes[0].axhline(u["proj"]["emo_acc"], color="#7b3fb0", ls=":", lw=1, label="Ultravox LLM-space tokens (4096-d)")
    axes[2].set_title("Prosody reconstruction MSE (distortion, ↓)", fontsize=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("rate  E[KL]  (nats / utterance)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "rd_curve.png", dpi=160)
    print("wrote", FIG / "rd_curve.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--device", default="cuda", help="cpu works too (all features are cached)")
    args = ap.parse_args()
    torch.set_num_threads(16)
    train = CremadSplit("train", device=args.device)
    test = CremadSplit("test", norm=train.norm, device=args.device)
    dirs = sorted(p.parent for p in Path("runs/vae").glob("*/ckpt.pt"))
    if args.runs:
        dirs = [d for d in dirs if d.name in args.runs]
    rows = reference_rows(train, test)
    for d in dirs:
        r = eval_run(d, train, test)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    plot(rows)


if __name__ == "__main__":
    main()
