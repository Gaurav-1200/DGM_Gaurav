"""Utterance-level prosody vector: the reconstruction target of the q_phi decoder.

Shape: [PROSODY_DIM] = 10 summary statistics + 32-point log-F0 contour + 32-point energy contour.

- F0 from librosa pYIN (60-500 Hz, 10 ms hop), in semitones re 100 Hz. Unvoiced frames are
  linearly interpolated for the contour; statistics use voiced frames only.
- Energy: frame RMS in dB (25 ms window, 10 ms hop).
- Contours are resampled to N_CONTOUR points over the utterance, so the vector is length-free.

Kept deliberately simple (no pyworld dependency): it is a decoder target, not a judge.
"""
import numpy as np

SR = 16000
HOP = 160
N_CONTOUR = 32
STAT_NAMES = (
    "f0_mean", "f0_std", "f0_p5", "f0_p95", "f0_slope",
    "voiced_ratio", "en_mean", "en_std", "en_p95", "dur",
)
PROSODY_DIM = len(STAT_NAMES) + 2 * N_CONTOUR


def _resample(x, n=N_CONTOUR):
    if len(x) == 0:
        return np.zeros(n, np.float32)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def prosody_vector(wav16: np.ndarray) -> np.ndarray:
    import librosa

    wav16 = np.asarray(wav16, dtype=np.float32)
    f0, voiced, _ = librosa.pyin(wav16, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=HOP)
    rms = librosa.feature.rms(y=wav16, frame_length=400, hop_length=HOP, center=True)[0]
    en = 20 * np.log10(np.maximum(rms, 1e-5))

    voiced = voiced & np.isfinite(f0)
    st = np.full(len(f0), np.nan, np.float32)
    st[voiced] = 12 * np.log2(f0[voiced] / 100.0)
    if voiced.sum() >= 2:
        idx = np.arange(len(st))
        st_interp = np.interp(idx, idx[voiced], st[voiced])
        v = st[voiced]
        slope = np.polyfit(idx[voiced] * HOP / SR, v, 1)[0]
        f0_stats = [v.mean(), v.std(), np.percentile(v, 5), np.percentile(v, 95), slope]
    else:  # whisper-like / fully unvoiced clip
        st_interp = np.zeros(len(st), np.float32)
        f0_stats = [0.0] * 5

    stats = f0_stats + [
        float(voiced.mean()), en.mean(), en.std(), np.percentile(en, 95), len(wav16) / SR,
    ]
    return np.concatenate([np.asarray(stats, np.float32), _resample(st_interp), _resample(en)])
