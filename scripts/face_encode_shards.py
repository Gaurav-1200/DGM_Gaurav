"""Pre-encode flowavatar's CREMA-D face shards into normalised VAE latents (one pass).

    python scripts/face_encode_shards.py

Writes data/cache/face/cremad_{train,val}.pt: list of
    {clip: "cremad_<stem>", emotion, speaker (V* index), lat [T,4,8,8] fp16 (normalised),
     audio [T,768] fp16 (WavLM-b+ last layer, 25 Hz)}
flowavatar's split is 90/10 *within* each actor, so val clips are unseen but their speakers are not
(the face model needs a trained identity token per speaker).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT, latent_stats, load_face_vae  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "flowavatar"))
from avatar import shards  # noqa: E402

EMO = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


@torch.no_grad()
def main():
    vae = load_face_vae()
    mu, sd = latent_stats()
    out_dir = Path("data/cache/face")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        clips = []
        for shard in shards.find_shards(str(FLOWAVATAR_ROOT / "data" / "processed" / "cremad" / split)):
            for key, arrays, meta in shards.iter_shard(shard):
                stem = key.split("_", 2)[2]  # cremad_<actor>_<stem>
                frames = torch.from_numpy(arrays["frames"]).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lat, _ = vae.encode(frames)
                lat = (lat.float() - mu) / sd
                clips.append({"clip": f"cremad_{stem}", "emotion": EMO[stem.split("_")[2]],
                              "speaker": int(meta["speaker_id"]), "lat": lat.half().cpu(),
                              "audio": torch.from_numpy(arrays["wavlm"].astype(np.float16))})
        torch.save(clips, out_dir / f"cremad_{split}.pt")
        n_fr = sum(len(c["lat"]) for c in clips)
        print(f"{split}: {len(clips)} clips, {n_fr} frames")


if __name__ == "__main__":
    main()
