import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from transformers import AutoFeatureExtractor, WavLMModel, WhisperFeatureExtractor, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CACHE_ROOT = Path("data/cache")
WAVLM_PATH = "/group-volume/g.gaurav0/wavlm-large"
WHISPER_PATH = "/group-volume/g.gaurav0/whisper-large-v3"
FASTER_WHISPER_PATH = "/group-volume/g.gaurav0/faster-whisper-large-v3"
NO_SPEECH_THRESHOLD = 0.6

vocos_mel_stft_cache = {}


def get_vocos_mel_spectrogram(
    waveform,
    n_fft=1024,
    n_mel_channels=100,
    target_sample_rate=24000,
    hop_length=256,
    win_length=1024,
):
    device = waveform.device
    key = f"{n_fft}_{n_mel_channels}_{target_sample_rate}_{hop_length}_{win_length}_{device}"
    if key not in vocos_mel_stft_cache:
        vocos_mel_stft_cache[key] = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mel_channels,
            power=1,
            center=True,
            normalized=False,
            norm=None,
        ).to(device)
    if len(waveform.shape) == 3:
        waveform = waveform.squeeze(1)  # 'b 1 nw -> b nw'

    assert len(waveform.shape) == 2

    mel = vocos_mel_stft_cache[key](waveform)
    mel = mel.clamp(min=1e-5).log()
    return mel


def read_manifest(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_wav(path, expected_sr):
    """Returns a 1-D float32 torch tensor in [-1, 1]."""
    x, sr = sf.read(path, dtype="float32")
    assert sr == expected_sr, f"{path}: {sr} Hz, expected {expected_sr}"
    assert x.ndim == 1, f"{path}: expected mono, got shape {x.shape}"
    return torch.from_numpy(x)


def out_path(feature, utt_id):
    ext = ".json" if feature == "asr" else ".npy"
    return CACHE_ROOT / feature / f"{utt_id}{ext}"


def save_output(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    else:
        # file handle, because np.save(str) would append another ".npy" to the tmp name
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(value, dtype=np.float16))
    os.replace(tmp, path)


def describe(value):
    if isinstance(value, dict):
        return "keys=" + ",".join(value)
    return f"shape={tuple(value.shape)} dtype={value.dtype}"


# ---------------------------------------------------------------- core (yours)
# Every extract_* takes (row, model, device) and returns either a 2-D numpy
# array (saved as float16 .npy) or, for asr, a JSON-serialisable dict.

def load_mel24(device):
    return None


def extract_mel24(row, model, device):
    """wav24 -> [100, T_mel] log-mel, numpy on CPU"""
    wav = load_wav(row["wav24"], 24000)
    wav = wav.unsqueeze(0).to(device)
    mel = get_vocos_mel_spectrogram(wav)
    return mel.squeeze(0).cpu().numpy()


def load_wavlm_l12(device):
    """returns whatever extract_wavlm_l12 needs (model + feature extractor), on device, eval mode"""
    processor = AutoFeatureExtractor.from_pretrained(WAVLM_PATH)
    model = WavLMModel.from_pretrained(WAVLM_PATH).to(device).eval()
    return processor, model


def extract_wavlm_l12(row, model, device):
    """wav16 -> [T_50hz, 1024] from hidden_states[12]"""
    processor, wavlm = model
    wav = load_wav(row["wav16"], 16000)
    # Feature extractor expects numpy or lists, so we convert the 1D tensor
    inputs = processor(wav.numpy(), sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)
    
    outputs = wavlm(input_values, output_hidden_states=True)
    h12 = outputs.hidden_states[12]
    return h12.squeeze(0).cpu().numpy()




def load_whisper_enc(device):
    processor = WhisperFeatureExtractor.from_pretrained(WHISPER_PATH)
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    encoder = WhisperModel.from_pretrained(WHISPER_PATH, torch_dtype=dtype).encoder.to(device).eval()
    return processor, encoder, dtype


def extract_whisper_enc(row, model, device):
    """wav16 -> [ceil(N*50/16000), 1280] last encoder layer, trimmed to the true length"""
    processor, encoder, dtype = model
    wav = load_wav(row["wav16"], 16000)
    inputs = processor(wav.numpy(), sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(device, dtype)
    # the extractor pads to 30 s -> 3000 mel frames -> 1500 encoder frames; everything past the true length is padding
    last_hidden_state = encoder(input_features).last_hidden_state
    num_frames = math.ceil(len(wav) * 50 / 16000)
    return last_hidden_state[0, :num_frames].float().cpu().numpy()


def load_asr(device):
    from faster_whisper import WhisperModel as FasterWhisperModel
    from bhaavsetu.eval import wer

    device = "cuda" if str(device).startswith("cuda") else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    model = FasterWhisperModel(FASTER_WHISPER_PATH, device=device, compute_type=compute_type)
    return model, wer


def extract_asr(row, model, device):
    """wav16 -> {"text_asr", "segments", "wer_vs_ref", "n_dropped_segments"}"""
    asr, wer = model
    wav = load_wav(row["wav16"], 16000)
    # transcribe() is lazy: nothing runs until the segments generator is consumed
    segments, _ = asr.transcribe(
        wav.numpy(), language="en", beam_size=1, vad_filter=True, word_timestamps=False
    )
    kept, dropped = [], 0
    for seg in segments:
        if seg.no_speech_prob > NO_SPEECH_THRESHOLD:
            dropped += 1
            continue
        kept.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
            "no_speech_prob": round(seg.no_speech_prob, 4),
            "avg_logprob": round(seg.avg_logprob, 4),
        })
    text_asr = " ".join(s["text"] for s in kept).strip()
    return {
        "text_asr": text_asr,
        "segments": kept,
        "n_dropped_segments": dropped,
        "wer_vs_ref": wer.wer(row["text"], text_asr, WHISPER_PATH),
    }


FEATURES = {
    "mel24": (load_mel24, extract_mel24),
    "wavlm_l12": (load_wavlm_l12, extract_wavlm_l12),
    "whisper_enc": (load_whisper_enc, extract_whisper_enc),
    "asr": (load_asr, extract_asr),
}


# ---------------------------------------------------------------- driver

def run(args):
    rows = []
    for manifest in args.manifest:
        rows += read_manifest(manifest)
    if args.limit is not None:
        rows = rows[: args.limit]

    load_fn, extract_fn = FEATURES[args.feature]
    model = load_fn(args.device)

    done = skipped = failed = 0
    t0 = time.time()
    for row in rows:
        path = out_path(args.feature, row["id"])
        if path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            with torch.inference_mode():
                value = extract_fn(row, model, args.device)
        except NotImplementedError:
            raise
        except Exception as e:
            failed += 1
            print(f"FAIL {row['id']}: {e!r}", flush=True)
            continue
        save_output(path, value)
        done += 1
        if done <= 3:
            print(f"{row['id']} dur={row['dur']}s {describe(value)}", flush=True)
        if done % 200 == 0:
            rate = done / (time.time() - t0)
            left = (len(rows) - skipped - failed - done) / rate
            print(f"{done}/{len(rows)} done, {rate:.1f} utt/s, ~{left / 60:.0f} min left", flush=True)

    print(f"[{args.feature}] done={done} skipped={skipped} failed={failed} "
          f"total={len(rows)} in {(time.time() - t0) / 60:.1f} min -> {CACHE_ROOT / args.feature}")


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute per-utterance feature caches from manifests.")
    parser.add_argument("--manifest", nargs="+", required=True, help="One or more manifest .jsonl files")
    parser.add_argument("--feature", choices=list(FEATURES), required=True, help="Which feature to compute")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N utterances")
    parser.add_argument("--overwrite", action="store_true", help="Recompute even if the output file exists")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    print(args)
    run(args)


if __name__ == "__main__":
    main()
