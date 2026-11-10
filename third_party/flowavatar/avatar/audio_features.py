"""Audio feature extraction for P0 preprocessing (SPEC §6 P0, D-003).

Canonical timeline: video is authoritative (25 fps, 40 ms hop). Audio is
resampled to 25 kHz and zero-padded/truncated to n_frames * 1000 samples so
that every feature (mel, WavLM) is per-frame aligned by construction.
Unit-tested in tests/test_p0_alignment.py (SPEC R4).
"""
from __future__ import annotations

import numpy as np
import librosa

# --- canonical constants -----------------------------------------------------
FPS = 25
FRAME_MS = 40
SR = 25_000                      # canonical sample rate (GRID native)
SAMPLES_PER_FRAME = SR * FRAME_MS // 1000  # = 1000 @ 25 kHz
N_MELS = 80
WAVLM_SR = 16_000                # WavLM-base-plus input rate
WAVLM_DIM = 768
WAVLM_STRIDE = 320               # 16k * 20 ms -> pair-pool to 40 ms (25 Hz)


def align_audio_to_frames(wav: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    """Resample to 25 kHz and fix length to exactly n_frames * 1000 samples.

    Short audio is zero-padded at the end; long audio is truncated. This makes
    the video timeline authoritative (GRID mirror audio is silence-trimmed while
    its lip ROIs keep the full ~3 s padding — see DECISIONS D-014).
    """
    target_len = n_frames * SAMPLES_PER_FRAME
    if sr != SR:
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SR)
    wav = np.asarray(wav, dtype=np.float32).flatten()
    if len(wav) >= target_len:
        return wav[:target_len]
    out = np.zeros(target_len, dtype=np.float32)
    out[: len(wav)] = wav
    return out


def compute_mel(wav_25k: np.ndarray, n_frames: int) -> np.ndarray:
    """80-d log-mel at exactly one frame per 40 ms hop. Returns (n_frames, 80)."""
    mel = librosa.feature.melspectrogram(
        y=wav_25k,
        sr=SR,
        n_fft=1024,
        hop_length=SAMPLES_PER_FRAME,
        win_length=1024,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=SR / 2,
        center=True,
    )
    logmel = np.log(mel + 1e-5).T.astype(np.float32)  # (t, 80)
    return logmel[:n_frames]


def pool_wavlm_to_frames(hidden: np.ndarray, n_frames: int) -> np.ndarray:
    """Pool WavLM hidden states (20 ms stride) to 40 ms frames.

    hidden: (T_h, 768) float. Frame i averages hidden[2i:2i+2]. Frames beyond
    the available hidden states get zeros. Pure numpy — unit-testable without
    loading the model.
    """
    hidden = np.asarray(hidden, dtype=np.float32)
    out = np.zeros((n_frames, hidden.shape[-1]), dtype=np.float32)
    n_h = hidden.shape[0]
    usable = min(n_frames, (n_h + 1) // 2)
    if usable == 0:
        return out
    stacked = hidden[: 2 * usable]
    if stacked.shape[0] % 2 == 1:
        stacked = np.concatenate([stacked, stacked[-1:]], axis=0)
    out[:usable] = stacked.reshape(usable, 2, -1).mean(axis=1)
    return out


class WavLMExtractor:
    """Frozen WavLM-base-plus per-frame features (768-d @ 25 Hz). D-003."""

    def __init__(self, ckpt_dir: str, device: str | None = None):
        import torch  # deferred heavy import
        from transformers import AutoFeatureExtractor, WavLMModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = AutoFeatureExtractor.from_pretrained(ckpt_dir)
        self.model = WavLMModel.from_pretrained(ckpt_dir).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def extract_batch(
        self, wavs_25k: list[np.ndarray], n_frames_list: list[int]
    ) -> list[np.ndarray]:
        """Batched extraction; each input is a 25 kHz wav aligned to n_frames.

        Returns a list of (n_frames_i, 768) float32 arrays.
        """
        torch = self.torch
        wavs_16k = [
            librosa.resample(w.astype(np.float32), orig_sr=SR, target_sr=WAVLM_SR)
            for w in wavs_25k
        ]
        inputs = self.extractor(
            wavs_16k, sampling_rate=WAVLM_SR, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            hidden = self.model(**inputs).last_hidden_state  # (B, T_h, 768) @20ms
        hidden = hidden.float().cpu().numpy()
        return [pool_wavlm_to_frames(h, n) for h, n in zip(hidden, n_frames_list)]

    def extract(self, wav_25k: np.ndarray, n_frames: int) -> np.ndarray:
        return self.extract_batch([wav_25k], [n_frames])[0]
