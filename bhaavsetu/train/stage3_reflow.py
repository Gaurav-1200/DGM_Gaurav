"""Stage 3b (RQ4): reflow-distil the z-conditioned face so 1 Euler step ~ the 4-step guided endpoint.

    python -m bhaavsetu.train.stage3_reflow --teacher runs/face/face_vib_C4/ckpt.pt --name face_vib_C4_reflow

Rectified-flow reflow (Liu et al., 2023), online: every step draws noise x0, runs the frozen teacher
(4 Euler steps, audio guidance s_a = 2 and z guidance s_z, i.e. 12 forward passes, no grad) to get
x1_hat, and trains the student on the straight path x_t = (1 - t) x0 + t x1_hat with target
v = x1_hat - x0, conditioned on the full (audio, identity, z). Guidance is baked into the student,
so its 1-step sampler is a single forward pass (12x fewer than the teacher's 4-step CFG sampler).
"""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.face.cfm_z import euler_sample_z
from bhaavsetu.train.stage3_face import T, FaceData, load_face_model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--s-audio", type=float, default=2.0)
    ap.add_argument("--s-z", type=float, default=1.5)
    ap.add_argument("--teacher-steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    teacher, tck = load_face_model(args.teacher)
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher).train()
    for p in student.parameters():
        p.requires_grad_(True)
    ema = copy.deepcopy(student).eval()
    post = all_posteriors(tck["vae"])
    data = FaceData("train", post)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
    out = Path("runs/face") / args.name
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "loss", "secs"])
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        _, audio, spk, mu, _ = data.batch(args.bs, gen)
        B = audio.shape[0]
        x0 = torch.randn(B, T, 4, 8, 8, device=audio.device)
        with torch.no_grad():
            x1 = euler_sample_z(teacher, x0.shape, audio, spk, mu, n_steps=args.teacher_steps,
                                s_audio=args.s_audio, s_z=args.s_z, z_init=x0.clone())
        t = torch.rand(B, device=audio.device)
        tb = t.view(-1, 1, 1, 1, 1)
        xt = (1 - tb) * x0 + tb * x1
        zeros3, zeros1 = torch.zeros(B, T, 3, device=audio.device), torch.zeros(B, T, 1, device=audio.device)
        v = student(xt, t, audio, zeros3, zeros1, spk, pz=mu)
        loss = ((v - (x1 - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), student.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:
            log.writerow([step, f"{run:.4f}", f"{time.time() - t0:.0f}"])
            log_f.flush()
            print(f"step {step} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
    log_f.close()
    cfg = dict(tck["config"]) | {"reflow": True, "teacher": args.teacher, "reflow_args": vars(args)}
    torch.save({"ema": ema.state_dict(), "d_z": tck["d_z"], "vae": tck["vae"], "config": cfg}, out / "ckpt.pt")
    print("saved", out / "ckpt.pt")


if __name__ == "__main__":
    main()
