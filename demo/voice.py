"""Kokoro TTS under the z_agent voice policy (speaking rate + style-vector blend toward a second voice)."""
import sys

import numpy as np

from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT

sys.path.insert(0, str(FLOWAVATAR_ROOT / "server"))
import tts_kokoro  # noqa: E402

BASE_VOICE = "af_heart"


def synth(text, pol, rate=24000, voice=BASE_VOICE):
    """text -> int16 PCM at `rate`. pol: agent_policy() dict (tts_speed, tts_blend, tts_alpha)."""
    if not text:
        return np.zeros(0, np.int16)
    eng = tts_kokoro.load_tts()
    style = tts_kokoro._voice_style(voice)
    if pol.get("tts_blend") and pol.get("tts_alpha", 0) > 0:
        style = (1 - pol["tts_alpha"]) * style + pol["tts_alpha"] * tts_kokoro._voice_style(pol["tts_blend"])
    speed = float(np.clip(pol.get("tts_speed", 1.0), 0.7, 1.4))
    with tts_kokoro._engine_lock:
        samples, native = eng.create(text, voice=style, speed=speed, lang="en-us")
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    return tts_kokoro.resample_pcm(pcm, int(native), rate)
