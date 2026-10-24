"""Cache WavLM layers and prosody vectors for every clip in the CREMA-D manifests.

Outputs (fp16 / fp32, resumable):
    data/cache/cremad/wavlm/<id>.npy     [4, T, 768] layers 3/6/9/12 at 50 Hz (fp16)
    data/cache/cremad/prosody.npz        ids [N], x [N, PROSODY_DIM] (fp32)

    python scripts/precompute_cremad.py [--limit N] [--workers 32]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.eval.common import read_manifest  # noqa: E402
from bhaavsetu.features.prosody import prosody_vector  # noqa: E402

CACHE = Path("data/cache/cremad")
SPLITS = ("train", "dev", "test")


def load(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000 and x.ndim == 1, path
    return x


def _prosody_job(row):
    return row["id"], prosody_vector(load(row["wav16"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-wavlm", action="store_true")
    args = ap.parse_args()

    rows = [r for s in SPLITS for r in read_manifest(f"data/manifests/cremad_{s}.jsonl")]
    rows = rows[: args.limit] if args.limit else rows

    if not args.skip_wavlm:
        from bhaavsetu.features.wavlm import WavLMFeaturizer

        out = CACHE / "wavlm"
        out.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rows if not (out / f"{r['id']}.npy").exists()]
        feat = WavLMFeaturizer()
        t0 = time.time()
        for r in tqdm(todo, desc="wavlm"):
            np.save(out / f"{r['id']}.npy", feat(load(r["wav16"])))
        print(f"wavlm: {len(todo)} clips in {time.time() - t0:.0f}s")

    t0 = time.time()
    with Pool(args.workers) as pool:
        res = list(tqdm(pool.imap(_prosody_job, rows, chunksize=8), total=len(rows), desc="prosody"))
    ids = np.array([i for i, _ in res])
    x = np.stack([v for _, v in res]).astype(np.float32)
    np.savez(CACHE / "prosody.npz", ids=ids, x=x)
    print(f"prosody: {x.shape} in {time.time() - t0:.0f}s, nan={np.isnan(x).sum()}")


if __name__ == "__main__":
    main()
