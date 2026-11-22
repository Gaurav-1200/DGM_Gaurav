"""Data preparation pipeline to process the Expresso-read dataset, resample audio, and generate train/dev/test manifests.(Week1.MD A.1, A.3)"""
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml
from datasets import Audio, load_dataset

# ----------------------------------------------------------------------------- config
REPO_ROOT = Path(__file__).resolve().parents[1]

HF_NAME = "ylacombe/expresso"
HF_CONFIG = "read"
CORPUS = "expresso"
LANG = "en"

DATA_DIR = "/group-volume/g.gaurav0/expresso/read"

# The read config has no "sympathetic"; emphasis/essentials/longform/singing are excluded.
KEEP_STYLES = ["default", "confused", "enunciated", "happy", "laughing", "sad", "whisper"]
MIN_DUR_S = 1.0
MAX_DUR_S = 15.0

TARGET_SRS = {"wav24": 24_000, "wav16": 16_000}
AUDIO_DIRS = {"wav24": "data/audio24k", "wav16": "data/audio16k"}
PEAK_DBFS = -1.0
RESAMPLE_QUALITY = "VHQ"

HOLDOUT_SPEAKERS = ["ex04"]
DEV_FRAC = 0.05
TEST_FRAC = 0.05
SEED = 1337

STYLE_MAP_PATH = REPO_ROOT / "configs/data/style_map.yaml"
MANIFEST_DIR = REPO_ROOT / "data/manifests"
MANIFEST_PREFIX = "expresso_read"

NUM_PROC = 8
LIMIT = None  # e.g. 50 for a smoke test; manifests are not written when set
OVERWRITE_AUDIO = True
OVERWRITE_MANIFESTS = True  # splits are written once; see Week1.MD E.8
# -----------------------------------------------------------------------------


def wav_path(key: str, utt_id: str) -> Path:
    """Constructs the destination file path for a given audio utterance."""
    return Path(AUDIO_DIRS[key]) / CORPUS / f"{utt_id}.wav"


def has_words(text:str) -> bool:
    """Checks if a given text transcript contains any alphanumeric characters."""
    return bool(text) and re.search(r"\w", text) is not None


def peak_normalize(y: np.ndarray) -> np.ndarray:
    """Scales an audio waveform so its peak amplitude matches the target PEAK_DBFS."""
    peak = np.abs(y).max()
    return y if peak == 0 else y * (10 ** (PEAK_DBFS / 20) / peak)


def process(ex:dict):
    """Processes a single dataset example: resamples, normalizes, and saves the audio to disk."""
    audio, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    dur = len(audio) / sr
    in_range = MIN_DUR_S <= dur <= MAX_DUR_S

    if in_range:
        for key, target_sr in TARGET_SRS.items():
            out = REPO_ROOT / wav_path(key, ex["id"])
            if out.exists() and not OVERWRITE_AUDIO:
                continue
            y = audio if sr == target_sr else soxr.resample(audio, sr, target_sr, quality=RESAMPLE_QUALITY)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            sf.write(tmp, peak_normalize(y), target_sr, subtype="PCM_16", format="WAV")
            os.replace(tmp, out)  # atomic, so a killed run never leaves a half-written wav

    return {"dur": round(dur, 3), "in_range": in_range}


def assign_splits(rows: list[dict]) -> None:
    """Deterministically divides metadata rows into train, dev, test, and holdout splits."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["speaker"], r["style"])].append(r)

    for (spk, style), cell in cells.items():
        if spk in HOLDOUT_SPEAKERS:
            for r in cell:
                r["split"] = "spk_holdout"
            continue
        cell.sort(key=lambda r: r["id"])
        # Per-cell seed: changing KEEP_STYLES never reshuffles other cells.
        random.Random(f"{SEED}-{spk}-{style}").shuffle(cell)
        n_test, n_dev = round(len(cell) * TEST_FRAC), round(len(cell) * DEV_FRAC)
        for i, r in enumerate(cell):
            r["split"] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"


def print_summary(rows: list[dict], drops: Counter) -> None:
    """Prints a terminal summary of dropped items, split counts, and disk usage."""
    print("\nDropped:", dict(drops) or "none")
    splits = ["train", "dev", "test", "spk_holdout"]
    counts = Counter((r["speaker"], r["style"], r["split"]) for r in rows)
    speakers = sorted({r["speaker"] for r in rows})

    print(f"\n{'speaker':<8}{'style':<12}" + "".join(f"{s:>12}" for s in splits))
    for spk in speakers:
        for style in KEEP_STYLES:
            cells = [counts[(spk, style, s)] for s in splits]
            flag = "  <-- EMPTY" if sum(cells) == 0 else ""
            print(f"{spk:<8}{style:<12}" + "".join(f"{c:>12}" for c in cells) + flag)

    for s in splits:
        sub = [r for r in rows if r["split"] == s]
        print(f"{s:<12} {len(sub):>6} utts  {sum(r['dur'] for r in sub) / 3600:6.2f} h")

    for key in AUDIO_DIRS:
        d = REPO_ROOT / AUDIO_DIRS[key] / CORPUS
        size = sum(f.stat().st_size for f in d.glob("*.wav")) if d.exists() else 0
        print(f"{AUDIO_DIRS[key]}/{CORPUS}: {size / 1e9:.2f} GB")


def write_manifests(rows: list[dict]) -> None:
    """Groups processed metadata by split and writes them to JSON Lines (.jsonl) manifest files."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        by_split[r["split"]].append(r)

    for split, split_rows in by_split.items():
        path = MANIFEST_DIR / f"{MANIFEST_PREFIX}_{split}.jsonl"
        if path.exists() and not OVERWRITE_MANIFESTS:
            print(f"{path.relative_to(REPO_ROOT)} exists, not overwriting (set OVERWRITE_MANIFESTS)")
            continue
        with open(path, "w") as f:
            for r in split_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {path.relative_to(REPO_ROOT)} ({len(split_rows)} lines)")


def main():
    """Main orchestrator: downloads data, applies filters, processes audio, assigns splits, and writes manifests."""
    style_map = yaml.safe_load(STYLE_MAP_PATH.read_text())[CORPUS]
    missing = set(KEEP_STYLES) - set(style_map)
    assert not missing, f"no emotion_coarse mapping for styles {missing} in {STYLE_MAP_PATH}"

    # ds = load_dataset(HF_NAME, HF_CONFIG, split="train").cast_column("audio", Audio(decode=False))
    # FOR SPACE PORTAL
    ds = load_dataset(
    "parquet",
    data_files={
        "train": f"{DATA_DIR}/train-*.parquet",
    },
    split="train",
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    if LIMIT:
        ds = ds.select(range(min(LIMIT, len(ds))))
    drops = Counter()

    n = len(ds)
    ds = ds.filter(lambda s: s in KEEP_STYLES, input_columns="style")
    drops["style"] = n - len(ds)

    n = len(ds)
    ds = ds.filter(has_words, input_columns="text")
    drops["empty_text"] = n - len(ds)

    ids = Counter(ds["id"])
    dup = [i for i, c in ids.items() if c > 1]
    assert not dup, f"duplicate ids after filtering would overwrite wavs: {dup[:5]}"

    # load_from_cache_file=False: the map writes wavs as a side effect, so a cache hit would skip them.
    ds = ds.map(process, remove_columns=["audio"], num_proc=NUM_PROC, load_from_cache_file=False,
                desc="resample + write")
    n = len(ds)
    ds = ds.filter(lambda k: k, input_columns="in_range")
    drops["duration"] = n - len(ds)

    rows = [
        {
            "id": ex["id"],
            "corpus": CORPUS,
            "wav24": str(wav_path("wav24", ex["id"])),
            "wav16": str(wav_path("wav16", ex["id"])),
            "text": ex["text"],
            "speaker": ex["speaker_id"],
            "style": ex["style"],
            "emotion_coarse": style_map[ex["style"]],
            "lang": LANG,
            "split": None,
            "dur": ex["dur"],
        }
        for ex in ds
    ]
    assign_splits(rows)
    print_summary(rows, drops)

    if LIMIT:
        print("\nLIMIT is set: skipping manifest writing.")
    else:
        write_manifests(rows)


if __name__ == "__main__":
    main()
