"""q_phi posteriors for every CREMA-D clip, cached next to the VAE checkpoint.

    post = all_posteriors("runs/vae/vib_C4/ckpt.pt")
    post["mu"][i], post["logvar"][i], post["ids"][i], post["emotion"][i], post["split"][i]

Also gives emotion prototypes in z-space (mean posterior mean of each emotion on train speakers),
which the demo uses as the agent's own target affect z_agent.
"""
from pathlib import Path

import torch

from bhaavsetu.data.cremad import EMOTIONS, CremadSplit


@torch.no_grad()
def all_posteriors(vae_path, refresh=False):
    from bhaavsetu.train.stage1_vae import load_vae

    cache = Path(vae_path).with_name("posteriors.pt")
    if cache.exists() and not refresh:
        return torch.load(cache, weights_only=False)
    vae, ck = load_vae(vae_path)
    out = {"ids": [], "mu": [], "logvar": [], "emotion": [], "split": [], "speaker": []}
    for split in ("train", "dev", "test"):
        data = CremadSplit(split, norm=ck["norm"])
        for i in range(0, data.n, 256):
            b = data.batch(range(i, min(i + 256, data.n)))
            mu, lv = vae.enc(b["h"], b["mask"])
            out["mu"].append(mu.cpu())
            out["logvar"].append(lv.cpu())
        out["ids"] += data.ids
        out["emotion"] += [r["emotion"] for r in data.rows]
        out["speaker"] += [r["speaker"] for r in data.rows]
        out["split"] += [split] * data.n
        del data
        torch.cuda.empty_cache()
    out["mu"], out["logvar"] = torch.cat(out["mu"]), torch.cat(out["logvar"])
    out["index"] = {cid: k for k, cid in enumerate(out["ids"])}
    out["prototypes"] = emotion_prototypes(out)
    torch.save(out, cache)
    return out


def emotion_prototypes(post):
    """{emotion: mean mu over train-split clips of that emotion} in z-space."""
    protos = {}
    for e in EMOTIONS:
        idx = [k for k, (em, sp) in enumerate(zip(post["emotion"], post["split"])) if em == e and sp == "train"]
        protos[e] = post["mu"][idx].mean(0)
    return protos
