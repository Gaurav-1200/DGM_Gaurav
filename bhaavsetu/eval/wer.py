"""WER judge: faster-whisper large-v3 transcript vs. the target text, after the Whisper English normaliser.

Why: style must not cost intelligibility. WER on *generated* audio against the text the TTS was asked
to say is the "did we break the TTS" guard in every later table. On ground-truth audio it is the
ASR ceiling (Whisper vs. Expresso transcripts), and should match data/cache/asr/<id>.json.

`normalize` / `wer` are shared with scripts/precompute_features.py so there is exactly one
normaliser in the project.
"""

import json
from functools import lru_cache
from pathlib import Path

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from bhaavsetu.eval.common import model_path

FASTER_WHISPER_PATH = model_path("faster-whisper-large-v3", "large-v3")
WHISPER_DIR = model_path("whisper-large-v3", None)  # only for normalizer.json (spelling map)
NO_SPEECH_THRESHOLD = 0.6  # Week1.MD E.1: Whisper hallucinates "Thank you." on silence

_model = None


@lru_cache(maxsize=None)
def get_normalizer(whisper_dir=None):
    """Whisper English normaliser; the spelling map (normalizer.json) comes from an HF whisper checkpoint dir."""
    spelling = {}
    if whisper_dir is not None:
        spelling = json.loads((Path(whisper_dir) / "normalizer.json").read_text(encoding="utf-8"))
    return EnglishTextNormalizer(spelling)


def normalize(text, whisper_dir=None):
    return get_normalizer(whisper_dir)(text)


def wer(ref, hyp, whisper_dir=None):
    """WER after normalising both sides; returns 1.0 when the reference is empty (or 0.0 if both are empty)."""
    ref_n = normalize(ref, whisper_dir)
    hyp_n = normalize(hyp, whisper_dir)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return float(jiwer.wer(ref_n, hyp_n))
