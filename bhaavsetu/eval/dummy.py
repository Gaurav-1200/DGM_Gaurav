"""Model-free judge used to test the harness plumbing (CPU box, synthetic wavs). Not a real metric.

    python -m bhaavsetu.eval.run --pred gt --manifest ... --judges dummy --out /tmp/x --judge-cache /tmp/x/cache
"""
import numpy as np


def score(pred_wav16, ref):
    rms = float(np.sqrt(np.mean(pred_wav16 ** 2)) + 1e-8)
    env = np.sqrt(np.convolve(pred_wav16 ** 2, np.ones(160) / 160, mode="valid")[::160])
    return {
        "dummy_dur": round(len(pred_wav16) / 16000, 3),
        "dummy_rms_db": 20 * np.log10(rms),
        "dummy_len_ratio": len(pred_wav16) / 16000 / ref["row"]["dur"],
        "dummy_same_as_gt": int(len(pred_wav16) == len(ref["gt_wav16"]) and np.allclose(pred_wav16, ref["gt_wav16"])),
        "dummy_env": env,  # array -> cached json only, not metrics.csv
    }
