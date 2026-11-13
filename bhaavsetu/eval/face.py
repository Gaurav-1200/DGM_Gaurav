"""RQ3-face / RQ4: does z reach the generated face, and does it survive few-step sampling?

    python -m bhaavsetu.eval.face --models runs/face/*/ckpt.pt

1. A latent-space emotion classifier (temporal conv over 8-frame windows of face-VAE latents) is
   trained on ground-truth CREMA-D train clips and scored on GT val clips (ceiling).
2. For every face model, val clips are generated from their own audio + identity (+ z of the clip),
   and the classifier reads the generated latents:
     emo_acc(z=own)      accuracy vs the clip's true emotion, for z-guidance s_z in {0, 1, 2, 3}
     follow_z (swap)     z replaced by the prototype of a *different* emotion: fraction of clips whose
                         predicted emotion follows z rather than the audio (controllability)
     latent_mse          distance to the GT latents (fidelity; should not get worse)
3. RQ4: the same metrics at 1 / 2 / 4 Euler steps.
Writes runs/face/summary.csv and reports/figures/face_*.png.
"""
import argparse
import csv
import glob
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bhaavsetu.data.cremad import EMOTIONS
from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT, build_z_model, euler_sample_z
from bhaavsetu.train.stage3_face import T, FaceData, load_face_model

OUT = Path("runs/face")


class LatentEmotionNet(nn.Module):
    def __init__(self, n=6):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(256, 256, 3, padding=1), nn.GELU(), nn.Dropout(0.2),
                                 nn.Conv1d(256, 256, 3, padding=1), nn.GELU())
        self.head = nn.Linear(512, n)

    def forward(self, lat):  # [B, T, 4, 8, 8]
        h = self.net(lat.flatten(2).transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1))


def windows(lat):
    n = len(lat) // T
    return lat[: n * T].view(n, T, *lat.shape[1:])


def train_classifier(train, steps=3000, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    clf = LatentEmotionNet().cuda()
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
    y_all = torch.tensor([EMOTIONS.index(e) for e in train.emotion], device="cuda")
    for _ in range(steps):
        ci = torch.randint(0, train.n, (128,), generator=gen).tolist()
        xs = []
        for c in ci:
            s = int(torch.randint(0, len(train.lat[c]) - T + 1, (1,), generator=gen))
            xs.append(train.lat[c][s: s + T].float())
        x = torch.stack(xs) + 0.1 * torch.randn(128, T, 4, 8, 8, device="cuda")  # noise: robustness to gen blur
        loss = nn.functional.cross_entropy(clf(x), y_all[torch.tensor(ci, device="cuda")])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return clf.eval()


@torch.no_grad()
def classify_clip(clf, lat):
    return clf(windows(lat).float()).softmax(-1).mean(0).argmax().item()


@torch.no_grad()
def generate_clip(model, data, c, pz, steps, s_z, seed, s_audio=2.0):
    w_audio = windows(data.audio[c].float())
    n = len(w_audio)
    g = torch.Generator(device="cuda").manual_seed(seed)
    spk = data.spk[c].repeat(n)
    pzb = None if pz is None else pz[None].expand(n, -1)
    return euler_sample_z(model, (n, T, 4, 8, 8), w_audio, spk, pzb, n_steps=steps, s_audio=s_audio, s_z=s_z,
                          generator=g).reshape(n * T, 4, 8, 8)


def evaluate_model(name, model, data, clf, protos, n_clips, steps_list=(4,), s_list=(0.0, 1.0, 2.0, 3.0), seed=0,
                   few_step_s=(1.0, 2.0), s_audio=2.0):
    rng = random.Random(seed)
    clips = rng.sample(range(data.n), min(n_clips, data.n))
    rows = []
    for steps in steps_list:
        for s_z in s_list if steps == 4 else few_step_s:
            acc, follow, mse, secs, n_win = [], [], [], 0.0, 0
            for c in clips:
                y = EMOTIONS.index(data.emotion[c])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen = generate_clip(model, data, c, data.mu[c], steps, s_z, seed=c, s_audio=s_audio)
                torch.cuda.synchronize()
                secs += time.perf_counter() - t0
                n_win += len(gen) // T
                acc.append(classify_clip(clf, gen) == y)
                gt = data.lat[c][: len(gen)].float()
                mse.append(((gen - gt) ** 2).mean().item())
                other = rng.choice([e for e in EMOTIONS if e != data.emotion[c]])
                gen_sw = generate_clip(model, data, c, protos[other].cuda(), steps, s_z, seed=c, s_audio=s_audio)
                follow.append(classify_clip(clf, gen_sw) == EMOTIONS.index(other))
            rows.append({"model": name, "steps": steps, "s_z": s_z, "n": len(clips),
                         "emo_acc": float(np.mean(acc)), "follow_z": float(np.mean(follow)),
                         "latent_mse": float(np.mean(mse)), "ms_per_window": 1000 * secs / max(n_win, 1)})
            print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["runs/face/*/ckpt.pt"])
    ap.add_argument("--vae", default=None, help="VAE whose posteriors define z (default: each model's own)")
    ap.add_argument("--n-clips", type=int, default=150)
    args = ap.parse_args()
    paths = sorted(sum([glob.glob(p) for p in args.models], []))
    vae = args.vae or torch.load(paths[0], map_location="cpu", weights_only=False)["vae"]
    post = all_posteriors(vae)
    train, val = FaceData("train", post), FaceData("val", post)
    spaces = {vae: (val, post["prototypes"])}

    def z_space(ck):
        """Val data + prototypes in the z space the model was trained on (C differs between face models)."""
        v = args.vae or ck.get("vae") or vae
        if v not in spaces:
            pv = all_posteriors(v)
            spaces[v] = (FaceData("val", pv), pv["prototypes"])
        return spaces[v]

    clf = train_classifier(train)
    ceil = np.mean([classify_clip(clf, val.lat[c]) == EMOTIONS.index(val.emotion[c]) for c in range(val.n)])
    rows = [{"model": "ground_truth", "steps": "", "s_z": "", "n": val.n, "emo_acc": float(ceil),
             "follow_z": "", "latent_mse": 0.0, "ms_per_window": ""}]
    print(rows[0], flush=True)

    base = build_z_model(post["mu"].shape[1], FLOWAVATAR_ROOT / "checkpoints" / "cfm" / "best.pt").eval()
    rows += evaluate_model("flowavatar_base", base, val, clf, post["prototypes"], args.n_clips, s_list=(1.0,))
    for p in paths:
        model, ck = load_face_model(p)
        name = Path(p).parent.name
        val, protos = z_space(ck)
        print(f"{name}: z from {args.vae or ck.get('vae') or vae}", flush=True)
        if ck["config"].get("reflow"):  # guidance distilled into the student: plain conditional sampling
            rows += evaluate_model(name, model, val, clf, protos, args.n_clips, steps_list=(1, 2, 4),
                                   s_list=(1.0,), few_step_s=(1.0,), s_audio=1.0)
        elif ck["config"]["no_z"]:
            rows += evaluate_model(name, model, val, clf, protos, args.n_clips, s_list=(1.0,))
        else:
            rows += evaluate_model(name, model, val, clf, protos, args.n_clips, steps_list=(1, 2, 4))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    print("wrote", OUT / "summary.csv")


if __name__ == "__main__":
    main()
