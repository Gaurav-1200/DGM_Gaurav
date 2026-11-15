"""Voice channel check (plan step 7): does the Kokoro voice policy carry z_agent's emotion at all?

    python -m bhaavsetu.eval.voice_policy --vae runs/vae/vib_C4/ckpt.pt --device cpu

Kokoro has no learned z conditioning (F5 + MeanFlow is Phase 2); the demo maps the agent's target
emotion to a speaking rate and a style-vector blend toward a second voice (demo/affect.py VOICE).
For the 12 CREMA-D sentences x 6 target emotions we synthesise with the policy on and off and report

  prosody   duration, median F0 (Hz), F0 spread (semitones), RMS energy (dB): librosa pYIN at 16 kHz;
  read-back q_phi's own emotion head on the agent's voice: P(target | voice) and 6-way accuracy.

The read-back is a closed loop on one z space: the same encoder that reads the user scores whether
the agent's voice lands near the intended emotion. It is out of domain for q_phi (trained on CREMA-D
actors, not on Kokoro), so treat it as a relative on-vs-off number, not an absolute accuracy.
Writes runs/voice/summary.json and runs/voice/table.md.
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch

from bhaavsetu.data.cremad import EMOTIONS
from demo.affect import VOICE, AffectEngine
from demo.voice import synth
from scripts.cremad_manifest import SENTENCES

SR = 16000


def prosody(wav16):
    f0, voiced, _ = librosa.pyin(wav16, fmin=65, fmax=500, sr=SR, frame_length=1024, hop_length=160)
    f0 = f0[voiced & np.isfinite(f0)]
    rms = librosa.feature.rms(y=wav16, frame_length=400, hop_length=160)[0]
    rms = rms[rms > 1e-3]
    st = 12 * np.log2(f0) if len(f0) else np.array([np.nan])
    return {"dur_s": len(wav16) / SR, "f0_med_hz": float(np.median(f0)) if len(f0) else float("nan"),
            "f0_spread_st": float(np.std(st)), "energy_db": float(20 * np.log10(rms.mean() + 1e-8))}


def policy(emotion, on):
    if not on:
        return {"tts_speed": 1.0, "tts_blend": None, "tts_alpha": 0.0}
    speed, voice, alpha = VOICE[emotion]
    return {"tts_speed": speed, "tts_blend": voice, "tts_alpha": alpha}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default="runs/vae/vib_C4/ckpt.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/voice")
    args = ap.parse_args(argv)
    torch.set_num_threads(16)
    eng = AffectEngine(args.vae, device=args.device)
    rows = []
    texts = list(SENTENCES.values())
    cache = {}
    for on in (False, True):
        for emo in EMOTIONS:
            for text in texts:
                key = (on and emo, text)  # policy off is the same audio for every target emotion
                if key not in cache:
                    pcm = synth(text, policy(emo, on), rate=SR)
                    wav = pcm.astype(np.float32) / 32767
                    cache[key] = prosody(wav) | {"read": eng.read(wav)["probs"]}
                r = cache[key]
                rows.append({"policy": "on" if on else "off", "target": emo, "text": text,
                             **{k: v for k, v in r.items() if k != "read"},
                             "p_target": r["read"][emo], "read": max(r["read"], key=r["read"].get)})
        print("policy", "on" if on else "off", "done", flush=True)

    summary = {}
    for pol in ("off", "on"):
        g = [r for r in rows if r["policy"] == pol]
        summary[pol] = {"p_target": float(np.mean([r["p_target"] for r in g])),
                        "acc": float(np.mean([r["read"] == r["target"] for r in g])),
                        "per_emotion": {}}
        for e in EMOTIONS:
            ge = [r for r in g if r["target"] == e]
            summary[pol]["per_emotion"][e] = {k: float(np.nanmean([r[k] for r in ge]))
                                             for k in ("dur_s", "f0_med_hz", "f0_spread_st", "energy_db", "p_target")}
            summary[pol]["per_emotion"][e]["acc"] = float(np.mean([r["read"] == e for r in ge]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "rows.json").write_text(json.dumps(rows, indent=1))

    lines = ["| target | policy | duration (s) | median F0 (Hz) | F0 spread (st) | energy (dB) | "
             "q_φ P(target) | q_φ read = target |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for e in EMOTIONS:
        for pol in ("off", "on"):
            s = summary[pol]["per_emotion"][e]
            lines.append(f"| {e} | {pol} | {s['dur_s']:.2f} | {s['f0_med_hz']:.0f} | {s['f0_spread_st']:.2f} | "
                         f"{s['energy_db']:.1f} | {s['p_target']:.3f} | {s['acc']:.2f} |")
    lines += ["", f"overall P(target): off {summary['off']['p_target']:.3f}, on {summary['on']['p_target']:.3f}; "
              f"read-back accuracy: off {summary['off']['acc']:.3f}, on {summary['on']['acc']:.3f} (chance 0.167)"]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
