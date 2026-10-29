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


# ---------------------------------------------------------------- judge interface

def load(device="cuda"):
    global _model
    from faster_whisper import WhisperModel

    dev = "cuda" if str(device).startswith("cuda") else "cpu"
    compute_type = "int8_float16" if dev == "cuda" else "int8"
    _model = WhisperModel(FASTER_WHISPER_PATH, device=dev, compute_type=compute_type, device_index=0)


def transcribe(wav16, language="en"):
    """16 kHz float32 -> (text, n_dropped_segments). Same settings as the asr cache."""
    if _model is None:
        load()
    segments, _ = _model.transcribe(
        wav16, language=language, beam_size=1, vad_filter=True, word_timestamps=False
    )
    kept, dropped = [], 0
    for seg in segments:  # generator: transcription happens here
        if seg.no_speech_prob > NO_SPEECH_THRESHOLD:
            dropped += 1
            continue
        kept.append(seg.text.strip())
    return " ".join(kept).strip(), dropped


def score(pred_wav16, ref):
    """-> {"wer": float, "text_asr": str, "asr_dropped_segments": int}"""
    row = ref["row"]
    text_asr, dropped = transcribe(pred_wav16, language=row.get("lang", "en"))
    return {
        "wer": wer(row["text"], text_asr, WHISPER_DIR),
        "text_asr": text_asr,
        "asr_dropped_segments": dropped,
    }
