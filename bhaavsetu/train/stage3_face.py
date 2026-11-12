"""Stage 3: fine-tune the flowavatar CFM-DiT with the paralinguistic latent z (l_style on the face).

    python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --name face_vib_C4
    python -m bhaavsetu.train.stage3_face --vae runs/vae/vib_C4/ckpt.pt --no-z --name face_noz   # control

Data: pre-encoded CREMA-D face latents (scripts/face_encode_shards.py). For each 8-frame window
the conditioning is the window's WavLM audio, the speaker V*-token and z ~ q_phi(z | h_clip) of
the *whole clip* (an utterance-level affect code). Rectified-flow velocity loss, per-factor
conditioning dropout (audio 0.1, identity 0.1, z 0.1), EMA 0.999.

The --no-z control is fine-tuned identically with z always null, so any gain of the z model is due
to z and not to extra CREMA-D-only training.
"""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT, build_z_model

T = 8


class FaceData:
    def __init__(self, split, post, device="cuda"):
        clips = torch.load(f"data/cache/face/cremad_{split}.pt", weights_only=False)
        clips = [c for c in clips if c["clip"] in post["index"] and len(c["lat"]) >= T]
        self.clips = clips
        self.lat = [c["lat"].to(device) for c in clips]
        self.audio = [c["audio"].to(device) for c in clips]
        self.spk = torch.tensor([c["speaker"] for c in clips], device=device)
        idx = torch.tensor([post["index"][c["clip"]] for c in clips])
        self.mu, self.logvar = post["mu"][idx].to(device), post["logvar"][idx].to(device)
        self.emotion = [c["emotion"] for c in clips]
        self.n = len(clips)

    def batch(self, bs, gen):
        ci = torch.randint(0, self.n, (bs,), generator=gen).tolist()
        lat, aud = [], []
        for c in ci:
            s = int(torch.randint(0, len(self.lat[c]) - T + 1, (1,), generator=gen))
            lat.append(self.lat[c][s: s + T])
            aud.append(self.audio[c][s: s + T])
        ci = torch.tensor(ci, device=self.spk.device)
        return torch.stack(lat).float(), torch.stack(aud).float(), self.spk[ci], self.mu[ci], self.logvar[ci]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-z", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-z", type=float, default=5e-4)
    ap.add_argument("--p-drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    out = Path("runs/face") / args.name
    out.mkdir(parents=True, exist_ok=True)
    post = all_posteriors(args.vae)
    data = FaceData("train", post)
    d_z = post["mu"].shape[1]
    model = build_z_model(d_z, FLOWAVATAR_ROOT / "checkpoints" / "cfm" / "best.pt").train()
    ema = copy.deepcopy(model).eval()
    z_params = list(model.c_omega.parameters()) + [model.null_z]
    z_ids = {id(p) for p in z_params}
    base_params = [p for p in model.parameters() if id(p) not in z_ids]
    opt = torch.optim.AdamW([{"params": base_params, "lr": args.lr}, {"params": z_params, "lr": args.lr_z}],
                            weight_decay=0.0)
    print(f"face clips: {data.n}; d_z={d_z}; no_z={args.no_z}", flush=True)

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "loss", "secs"])
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        x1, audio, spk, mu, lv = data.batch(args.bs, gen)
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        tb = t.view(-1, 1, 1, 1, 1)
        xt = (1 - tb) * x0 + tb * x1
        pz = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        drop = lambda: torch.rand(B, device=x1.device) < args.p_drop  # noqa: E731
        drop_z = torch.ones(B, dtype=torch.bool, device=x1.device) if args.no_z else drop()
        v = model(xt, t, audio, torch.zeros(B, T, 3, device=x1.device), torch.zeros(B, T, 1, device=x1.device),
                  spk, pz=pz, drop_z=drop_z, drop_audio=drop(), drop_identity=drop())
        loss = ((v - (x1 - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0:
            log.writerow([step, f"{run:.4f}", f"{time.time() - t0:.0f}"])
            log_f.flush()
            print(f"step {step} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
    log_f.close()
    torch.save({"ema": ema.state_dict(), "d_z": d_z, "vae": args.vae, "config": vars(args)}, out / "ckpt.pt")
    print("saved", out / "ckpt.pt")


def load_face_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_z_model(ck["d_z"], device="cpu", n_speakers=ck["ema"]["v_tokens"].shape[0])
    model.load_state_dict(ck["ema"])
    return model.to(device).eval(), ck


if __name__ == "__main__":
    main()
