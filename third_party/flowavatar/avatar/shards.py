"""Sharded dataset IO for P0 (DECISIONS D-012).

WebDataset-layout tar shards written with the stdlib tarfile module (no extra
dependency). One example per utterance key, members:

    {key}.frames.npy   uint8  (N, 64, 64, 3)   mouth crops @25 fps, RGB
    {key}.mel.npy      f32    (N, 80)          log-mel @40 ms hop
    {key}.wavlm.npy    f16    (N, 768)         frozen WavLM feats @40 ms
    {key}.pose.npy     f32    (N, 3)           pitch/yaw/roll (radians)
    {key}.blink.npy    f32    (N,)             eye-openness code (1 = open)
    {key}.meta.json    json   speaker_id, utt_id, dataset, split, n_frames, ...

Layout: {out_root}/{dataset}/{split}/{dataset}-{split}-{shard:05d}.tar
"""
from __future__ import annotations

import io
import json
import os
import tarfile

import numpy as np

MEMBERS = ("frames", "mel", "wavlm", "pose", "blink")
DTYPES = {"frames": np.uint8, "mel": np.float32, "wavlm": np.float16,
          "pose": np.float32, "blink": np.float32}


class ShardWriter:
    """Writes examples into tar shards of `shard_size` examples each."""

    def __init__(self, out_dir: str, prefix: str, shard_size: int = 500):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.count = 0  # examples in current shard
        self.shard_idx = 0
        self.total_examples = 0
        self.tar = None
        os.makedirs(out_dir, exist_ok=True)

    def _open(self):
        path = os.path.join(
            self.out_dir, f"{self.prefix}-{self.shard_idx:05d}.tar"
        )
        self.tar = tarfile.open(path, "w")
        self.path = path

    def add(self, key: str, arrays: dict, meta: dict):
        if self.tar is None or self.count >= self.shard_size:
            self.close_shard()
            self._open()
            self.shard_idx += 1
        for name in MEMBERS:
            arr = np.ascontiguousarray(arrays[name]).astype(DTYPES[name])
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            self._add_bytes(f"{key}.{name}.npy", buf.getvalue())
        meta_json = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        self._add_bytes(f"{key}.meta.json", meta_json)
        self.count += 1
        self.total_examples += 1

    def _add_bytes(self, name: str, data: bytes):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        self.tar.addfile(info, io.BytesIO(data))

    def close_shard(self):
        if self.tar is not None:
            self.tar.close()
            self.tar = None
            self.count = 0

    def close(self):
        self.close_shard()

    @property
    def n_shards(self) -> int:
        return self.shard_idx


def iter_shard(shard_path: str):
    """Yield (key, arrays dict, meta dict) for each example in a shard."""
    with tarfile.open(shard_path, "r") as tar:
        by_key: dict[str, dict] = {}
        for member in tar:
            name = member.name  # {key}.{field}.npy | {key}.meta.json
            data = tar.extractfile(member).read()
            if name.endswith(".meta.json"):
                by_key[name[: -len(".meta.json")]]["meta"] = json.loads(
                    data.decode("utf-8")
                )
            else:
                stem, _, _ext = name.rpartition(".")
                key, _, field = stem.rpartition(".")
                by_key.setdefault(key, {})[field] = np.load(
                    io.BytesIO(data), allow_pickle=False
                )
        for key, entry in by_key.items():
            meta = entry.pop("meta", {})
            yield key, entry, meta


def find_shards(split_dir: str) -> list[str]:
    if not os.path.isdir(split_dir):
        return []
    return sorted(
        os.path.join(split_dir, f) for f in os.listdir(split_dir) if f.endswith(".tar")
    )
