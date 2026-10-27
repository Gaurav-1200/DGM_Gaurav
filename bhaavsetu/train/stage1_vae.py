"""Stage 1: train the paralinguistic VAE at one capacity C (nats).

    python -m bhaavsetu.train.stage1_vae --C 8 --name C8
    python -m bhaavsetu.train.stage1_vae --C 8 --lam-emo 1 --name vib_C8      # VIB variant
    python -m bhaavsetu.train.stage1_vae --C 8 --no-s --name nos_C8           # ablation: no speaker ref
    python -m bhaavsetu.train.stage1_vae --C 8 --lam-adv 0.1 --name adv_C8    # GRL speaker adversary

Writes runs/vae/<name>/{ckpt.pt, log.csv}. The capacity C is warmed up linearly from 0 over
the first 30 % of steps; the model is selected on dev reconstruction at the end of training.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from bhaavsetu.data.cremad import CremadSplit, x_weights
from bhaavsetu.models.para_encoder import ParaVAE


@torch.no_grad()
def evaluate(model, data, bs=256):
    model.eval()
    recon, kl = [], []
    for i in range(0, data.n, bs):
        b = data.batch(range(i, min(i + bs, data.n)))
        mu, logvar = model.enc(b["h"], b["mask"])
        x_hat = model.dec(mu, b["s"], b["t"])
        recon.append(model.recon_nll(x_hat, b["x"]))
        kl.append((0.5 * (logvar.exp() + mu ** 2 - 1 - logvar)).sum(-1))
    model.train()
    return torch.cat(recon).mean().item(), torch.cat(kl).mean().item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, required=True)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--beta", type=float, default=50.0)
    ap.add_argument("--lam-emo", type=float, default=0.0)
    ap.add_argument("--lam-adv", type=float, default=0.0)
    ap.add_argument("--no-s", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=None, help="reuse already-loaded (train, dev) splits")
    args = ap.parse_args(argv)
    return run(args)


def run(args, splits=None):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path("runs/vae") / args.name
    out.mkdir(parents=True, exist_ok=True)

    if splits is None:
        train = CremadSplit("train")
        dev = CremadSplit("dev", norm=train.norm)
    else:
        train, dev = splits

    model = ParaVAE(s_dim=train.s.shape[1], x_dim=train.x.shape[1], d=args.d,
                    n_speakers=len(train.spk_names), use_s=not args.no_s,
                    x_weights=x_weights()).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    warm = int(0.3 * args.steps)

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "C_t", "loss", "recon", "kl", "active", "dev_recon", "dev_kl"])
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = np.random.randint(0, train.n, args.bs)
        C_t = args.C * min(1.0, step / max(warm, 1))
        loss, logs = model.loss(train.batch(idx), C=C_t, beta=args.beta,
                                lam_emo=args.lam_emo, lam_adv=args.lam_adv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            dr, dk = evaluate(model, dev)
            log.writerow([step, f"{C_t:.3f}", f"{logs['loss']:.3f}", f"{logs['recon']:.3f}",
                          f"{logs['kl']:.3f}", logs["active"], f"{dr:.3f}", f"{dk:.3f}"])
            log_f.flush()
    log_f.close()

    dev_recon, dev_kl = evaluate(model, dev)
    cfg = vars(args).copy()
    cfg.pop("data", None)
    torch.save({"config": cfg, "state": model.state_dict(), "norm": train.norm,
                "s_dim": train.s.shape[1], "x_dim": train.x.shape[1],
                "n_speakers": len(train.spk_names)}, out / "ckpt.pt")
    summary = {"name": args.name, "C": args.C, "dev_recon": dev_recon, "dev_kl": dev_kl,
               "secs": round(time.time() - t0, 1)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return model, summary


def load_vae(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    model = ParaVAE(s_dim=ck["s_dim"], x_dim=ck["x_dim"], d=c["d"], n_speakers=ck["n_speakers"],
                    use_s=not c["no_s"], x_weights=x_weights()).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck


if __name__ == "__main__":
    main()
