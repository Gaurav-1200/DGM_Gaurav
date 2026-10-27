"""Capacity sweep for the paralinguistic VAE (loads the cached features once).

    python scripts/sweep_capacity.py                 # full sweep
    python scripts/sweep_capacity.py --only unsup    # one family

Families:
    unsup  recon + beta|KL - C|                            C in CS
    vib    + lam_emo * CE(emotion | z)                     C in CS
    nos    unsup without the speaker reference s           C in {4, 16}
    adv    unsup + gradient-reversal speaker adversary     C in {4, 16}
    seeds  extra seeds for unsup/vib at C in {2, 8}
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.data.cremad import CremadSplit  # noqa: E402
from bhaavsetu.train.stage1_vae import run  # noqa: E402

CS = (0.5, 1, 2, 4, 8, 16, 32)


def cfg(name, C, **kw):
    base = dict(C=float(C), d=16, beta=50.0, lam_emo=0.0, lam_adv=0.0, no_s=False,
                steps=4000, bs=64, lr=1e-3, seed=0, name=name)
    base.update(kw)
    return SimpleNamespace(**base)


def configs():
    out = {"unsup": [cfg(f"unsup_C{C}", C) for C in CS],
           "vib": [cfg(f"vib_C{C}", C, lam_emo=1.0) for C in CS],
           "nos": [cfg(f"nos_C{C}", C, no_s=True) for C in (4, 16)],
           "adv": [cfg(f"adv_C{C}", C, lam_adv=0.1) for C in (4, 16)],
           "seeds": [cfg(f"{fam}_C{C}_s{s}", C, seed=s, lam_emo=1.0 if fam == "vib" else 0.0)
                     for fam in ("unsup", "vib") for C in (2, 8) for s in (1, 2)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    train = CremadSplit("train")
    dev = CremadSplit("dev", norm=train.norm)
    for fam, runs in configs().items():
        if args.only and fam not in args.only:
            continue
        for c in runs:
            if args.steps:
                c.steps = args.steps
            if args.skip_done and (Path("runs/vae") / c.name / "ckpt.pt").exists():
                continue
            run(c, splits=(train, dev))


if __name__ == "__main__":
    main()
