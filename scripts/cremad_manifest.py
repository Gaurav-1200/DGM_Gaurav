"""Build speaker-disjoint CREMA-D manifests.

CREMA-D: 91 actors x 12 lexically neutral sentences x 6 emotions (+ intensity for one sentence).
Every sentence is spoken in every emotion, which makes it a ready-made lexical/acoustic
conflict set: same words, different delivery.

Expects data/raw/cremad/AudioWAV/*.wav (16 kHz mono). Writes
data/manifests/cremad_{train,dev,test}.jsonl with the same schema as the Expresso manifests
plus `emotion`, `intensity`, `sentence`.

    python scripts/cremad_manifest.py
"""
import argparse
import json
import random
from pathlib import Path

import soundfile as sf

SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
EMOTIONS = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
INTENSITY = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified", "X": "unspecified"}  # one file is *_X.wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/cremad/AudioWAV")
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--n-dev", type=int, default=9)
    ap.add_argument("--n-test", type=int, default=9)
    ap.add_argument("--min-dur", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rows, skipped = [], []
    for wav in sorted(Path(args.root).glob("*.wav")):
        actor, sent, emo, inten = wav.stem.split("_")
        try:
            info = sf.info(str(wav))
            dur = info.frames / info.samplerate
        except RuntimeError:
            skipped.append((wav.stem, "unreadable"))
            continue
        if dur < args.min_dur:
            skipped.append((wav.stem, f"dur={dur:.2f}"))
            continue
        rows.append({
            "id": f"cremad_{wav.stem}",
            "corpus": "cremad",
            "wav16": str(wav),
            "text": SENTENCES[sent],
            "sentence": sent,
            "speaker": actor,
            "emotion": EMOTIONS[emo],
            "intensity": INTENSITY[inten],
            "lang": "en",
            "dur": round(dur, 3),
        })

    actors = sorted({r["speaker"] for r in rows})
    random.Random(args.seed).shuffle(actors)
    test = set(actors[: args.n_test])
    dev = set(actors[args.n_test: args.n_test + args.n_dev])
    for r in rows:
        r["split"] = "test" if r["speaker"] in test else "dev" if r["speaker"] in dev else "train"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == split]
        with open(out / f"cremad_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_spk = len({r["speaker"] for r in part})
        print(f"{split:5s}: {len(part):5d} clips, {n_spk:2d} speakers")
    print(f"skipped {len(skipped)}: {skipped[:10]}")


if __name__ == "__main__":
    main()
