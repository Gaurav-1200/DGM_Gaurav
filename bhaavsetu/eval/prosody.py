"""Prosody judge: F0 and energy contours, global statistics and DTW-aligned agreement with the reference.

Why: emotion2vec gives one label per clip; prosody contours measure *how much* of the delivery came
through (pitch movement, loudness), and they are sensitive to styles the emotion judge is blind to.
F0 correlation is the second y-axis of the rate–distortion curve.

Two kinds of numbers (Week1.MD B.2):
  global, un-aligned statistics of the prediction alone  -> cheap, often as diagnostic
  contour agreement with the reference (DTW-aligned)     -> Pearson r and RMSE
On the ground-truth run pred == reference, so f0_r = energy_r = 1.0 by construction; the useful
output of that run is the *cache* (f0, energy_db per utterance) that later runs compare against via
ref["gt"].

Contracts (all at 10 ms frames, 16 kHz input):
  f0_contour(wav16)     -> float64 [T], Hz, 0.0 on unvoiced frames. pyworld harvest + stonemask.
                           T = len(wav16) // 160 + 1 (pyworld's frame count).
  energy_contour(wav16) -> float64 [T], dB: RMS over 25 ms windows (400 samples), 10 ms hop (160),
                           20*log10(rms + 1e-8). Centre-padded with 200 zeros per side so that T
                           matches f0_contour exactly.
  contour_similarity(pred_c, ref_c, voiced_only) -> (pearson_r, rmse, n_aligned)
                           1. F0 (voiced_only=True): keep voiced frames only (f0 > 0) on each side,
                              then semitones = 12*log2(Hz). Energy (voiced_only=False): as given.
                           2. z-score each contour (per utterance) before DTW: Pearson r is invariant
                              to affine maps anyway, but DTW's cost and the RMSE are not, so this stops
                              pitch-range differences between speakers from steering the alignment
                              (Week1.MD E.7 asks for per-speaker z-scoring; per-utterance is the
                              per-speaker version for a single clip, note the choice in NOTES.md);
                           3. exact DTW (dtw_path below, |x-y| cost, steps (1,0)/(0,1)/(1,1)) on the
                              z-scored contours -> path of (i, j) pairs; gather the aligned *raw*
                              values and compute Pearson r and RMSE (semitones for F0, dB for energy);
                           4. (nan, nan, 0) if either side has < MIN_VOICED_FRAMES frames.
  dtw_path(a, b)        -> int array [L, 2]. Exact O(N*M) DTW vectorised along anti-diagonals in
                           numpy (~50 ms for 1000x1000). fastdtw (named in Week1.MD) has no Python
                           3.13 wheel and its build failed on the dev box; this removes the dependency
                           and is exact rather than radius-approximate.

Checks (run the self-test below):
  - f0 of a 220 Hz sine ≈ 220 everywhere; silence -> all zeros; a 3 s clip -> 301 frames;
  - contour_similarity(c, c) -> r = 1.0, rmse = 0.0;
  - dtw_path agrees with a brute-force reference implementation on random inputs;
  - r should drop clearly when comparing a happy clip to a sad one of the same text (GPU box, by ear).

Run (GPU box, repo root; ground-truth row, this judge alone):
  python -m bhaavsetu.eval.run --pred gt --manifest data/manifests/expresso_read_test.jsonl --judges prosody
Self-test (any box with numpy + pyworld, no data needed):
  python -m bhaavsetu.eval.prosody
"""
import numpy as np

from bhaavsetu.eval.common import SR

FRAME_PERIOD_MS = 10.0
ENERGY_WIN = 400
ENERGY_HOP = 160
MIN_VOICED_FRAMES = 10
EPS = 1e-8


# ---------------------------------------------------------------- contours

def f0_contour(wav16):
    """1-D float32/64 at 16 kHz -> float64 [T] in Hz, 0.0 where unvoiced. T = len // 160 + 1."""
    import pyworld as pw  # imported here so the harness imports on machines without pyworld

    x = np.ascontiguousarray(np.asarray(wav16, dtype=np.float64))
    if len(x) == 0:
        return np.zeros(1, dtype=np.float64)
    # harvest: robust F0 candidates + voicing decision; stonemask: refines each voiced frame's F0.
    f0, t = pw.harvest(x, SR, frame_period=FRAME_PERIOD_MS)
    f0 = pw.stonemask(x, f0, t, SR)
    f0 = np.asarray(f0, dtype=np.float64)
    f0[~np.isfinite(f0)] = 0.0
    f0[f0 < 0] = 0.0
    return f0


def energy_contour(wav16):
    """1-D at 16 kHz -> float64 [T] in dB, RMS over ENERGY_WIN with ENERGY_HOP. T = len // 160 + 1."""
    x = np.asarray(wav16, dtype=np.float64)
    pad = ENERGY_WIN // 2
    xp = np.pad(x, (pad, pad))  # centre the window on each hop, like f0 frames are centred
    n_frames = len(x) // ENERGY_HOP + 1
    frames = np.lib.stride_tricks.sliding_window_view(xp, ENERGY_WIN)[::ENERGY_HOP][:n_frames]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20.0 * np.log10(rms + EPS)


# ---------------------------------------------------------------- alignment

def zscore(c):
    c = np.asarray(c, dtype=np.float64)
    return (c - c.mean()) / max(float(c.std()), EPS)


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or a.std() < EPS or b.std() < EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def dtw_path(a, b):
    """Exact DTW between 1-D sequences with |x - y| cost. Returns int array [L, 2] of (i, j), both
    ends anchored: path[0] = (0, 0), path[-1] = (n-1, m-1). Steps: (1,0), (0,1), (1,1)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("dtw_path: empty sequence")
    cost = np.abs(a[:, None] - b[None, :])
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)  # padded: D[i, j] covers a[:i], b[:j]
    D[0, 0] = 0.0
    # Cell (i, j) depends on (i-1, j), (i, j-1) [anti-diagonal k-1] and (i-1, j-1) [k-2],
    # so every anti-diagonal i + j = k can be filled in one vectorised step.
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        best = np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
        D[i, j] = cost[i - 1, j - 1] + best
    # Backtrack from (n, m) in the padded matrix to (1, 1); prefer the diagonal on ties.
    i, j = n, m
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        cands = ((D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1))
        _, i, j = min(cands, key=lambda c: c[0])
        path.append((i - 1, j - 1))
    return np.asarray(path[::-1], dtype=np.int64)


def contour_similarity(pred_c, ref_c, voiced_only):
    """-> (pearson_r, rmse, n_aligned); (nan, nan, 0) when too few frames.

    voiced_only=True is the F0 mode: unvoiced frames (0 Hz) are dropped on each side independently
    and the comparison happens in semitones. voiced_only=False compares the contours as given (dB)."""
    a = np.asarray(pred_c, dtype=np.float64)
    b = np.asarray(ref_c, dtype=np.float64)
    if voiced_only:
        a = a[a > 0]
        b = b[b > 0]
    if len(a) < MIN_VOICED_FRAMES or len(b) < MIN_VOICED_FRAMES:
        return float("nan"), float("nan"), 0
    if voiced_only:
        a = 12.0 * np.log2(a)
        b = 12.0 * np.log2(b)
    path = dtw_path(zscore(a), zscore(b))
    pa, pb = a[path[:, 0]], b[path[:, 1]]
    rmse = float(np.sqrt(np.mean((pa - pb) ** 2)))
    return pearson(pa, pb), rmse, int(len(path))


# ---------------------------------------------------------------- boilerplate

def global_stats(f0, energy_db, n_words, dur_s):
    voiced = f0[f0 > 0]
    out = {
        "voiced_ratio": float(len(voiced) / max(len(f0), 1)),
        "energy_mean_db": float(np.mean(energy_db)) if len(energy_db) else float("nan"),
        "speaking_rate_wps": float(n_words / dur_s) if dur_s > 0 else float("nan"),
    }
    if len(voiced) >= MIN_VOICED_FRAMES:
        st = 12.0 * np.log2(voiced)
        out["f0_mean_hz"] = float(np.exp(np.mean(np.log(voiced))))  # geometric mean = mean in log domain
        out["f0_std_st"] = float(np.std(st))
    else:
        out["f0_mean_hz"] = float("nan")
        out["f0_std_st"] = float("nan")
    return out


def reference_contours(ref):
    """(f0, energy_db) of the user/ground-truth audio: from the judge_gt cache when present."""
    gt = ref.get("gt") or {}
    if gt.get("f0") is not None and gt.get("energy_db") is not None:
        return np.asarray(gt["f0"], dtype=np.float64), np.asarray(gt["energy_db"], dtype=np.float64)
    return f0_contour(ref["gt_wav16"]), energy_contour(ref["gt_wav16"])


def score(pred_wav16, ref):
    """-> global stats + {"f0_r", "f0_rmse_st", "energy_r", "energy_rmse_db", "n_aligned"} + arrays {"f0", "energy_db"}"""
    f0 = f0_contour(pred_wav16)
    energy_db = energy_contour(pred_wav16)
    T = min(len(f0), len(energy_db))  # equal by construction; trim defensively rather than assert
    f0, energy_db = f0[:T], energy_db[:T]
    row = ref["row"]
    out = global_stats(f0, energy_db, n_words=len(row["text"].split()), dur_s=len(pred_wav16) / SR)

    if ref.get("pred_is_gt"):
        ref_f0, ref_energy = f0, energy_db
    else:
        ref_f0, ref_energy = reference_contours(ref)
    out["f0_r"], out["f0_rmse_st"], out["n_aligned"] = contour_similarity(f0, ref_f0, voiced_only=True)
    out["energy_r"], out["energy_rmse_db"], _ = contour_similarity(energy_db, ref_energy, voiced_only=False)

    out["f0"] = f0
    out["energy_db"] = energy_db
    return out


# ---------------------------------------------------------------- self-test

def _dtw_brute(a, b):
    """Reference DTW cost, plain double loop, for checking dtw_path."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def _self_test():
    rng = np.random.default_rng(0)
    t = np.arange(int(3 * SR)) / SR

    # dtw_path is exact: path cost equals the brute-force optimum, ends are anchored, steps valid.
    for _ in range(5):
        a, b = rng.normal(size=rng.integers(5, 40)), rng.normal(size=rng.integers(5, 40))
        p = dtw_path(a, b)
        assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (len(a) - 1, len(b) - 1)
        steps = np.diff(p, axis=0)
        assert steps.min() >= 0 and steps.max() <= 1 and (steps.sum(axis=1) >= 1).all()
        assert abs(np.abs(a[p[:, 0]] - b[p[:, 1]]).sum() - _dtw_brute(a, b)) < 1e-9
    print("dtw_path   ok  (matches brute force)")

    # contour_similarity(c, c) is perfect; a time-warped copy stays highly correlated.
    c = 200.0 + 30.0 * np.sin(np.linspace(0, 6, 300))
    r, rmse, n = contour_similarity(c, c, voiced_only=True)
    assert abs(r - 1.0) < 1e-9 and rmse < 1e-9 and n == 300, (r, rmse, n)
    warped = np.interp(np.linspace(0, 1, 240) ** 1.3, np.linspace(0, 1, 300), c)
    r_w, rmse_w, _ = contour_similarity(warped, c, voiced_only=True)
    r_n, _, _ = contour_similarity(200.0 + 30.0 * rng.normal(size=300), c, voiced_only=True)
    assert r_w > 0.95 and r_w > r_n, (r_w, r_n)
    print(f"similarity ok  (self r=1, warped r={r_w:.3f} rmse={rmse_w:.2f} st, noise r={r_n:.3f})")

    # energy: silence floors at -160 dB, a half-scale sine sits at -9 dB, frame count = len//160 + 1.
    # The -60 dB noise matters for the f0 check below: harvest marks a *bit-perfect* periodic signal
    # as unvoiced (1/301 frames, dio does not); any real recording is noisy enough.
    sine = (0.5 * np.sin(2 * np.pi * 220 * t) + 1e-3 * rng.normal(size=len(t))).astype(np.float32)
    e = energy_contour(sine)
    assert len(e) == len(sine) // ENERGY_HOP + 1 == 301, len(e)
    assert abs(np.median(e) - 20 * np.log10(0.5 / np.sqrt(2))) < 0.5, np.median(e)
    assert np.allclose(energy_contour(np.zeros(SR, dtype=np.float32)), 20 * np.log10(EPS))
    print(f"energy     ok  (301 frames, sine median {np.median(e):.1f} dB)")

    # f0: needs pyworld.
    try:
        import pyworld  # noqa: F401
    except ImportError:
        print("f0         skipped (pyworld not installed)")
        return
    f0 = f0_contour(sine)
    assert len(f0) == len(e), (len(f0), len(e))
    voiced = f0[f0 > 0]
    assert len(voiced) > 0.9 * len(f0) and abs(np.median(voiced) - 220) < 2, (len(voiced), np.median(voiced))
    assert not (f0_contour(np.zeros(SR, dtype=np.float32)) > 0).any()
    row = {"text": "a three second sine wave"}
    out = score(sine, {"row": row, "pred_is_gt": True})
    assert abs(out["f0_r"] - 1.0) < 1e-9 and out["f0_rmse_st"] < 1e-9 and abs(out["energy_r"] - 1.0) < 1e-9
    print(f"f0         ok  (median {np.median(voiced):.1f} Hz, voiced {out['voiced_ratio']:.2f}, "
          f"f0_mean {out['f0_mean_hz']:.1f} Hz); gt-row score keys: {sorted(out)}")


if __name__ == "__main__":
    _self_test()
