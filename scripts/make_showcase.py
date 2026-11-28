"""Figures, examples and media for the submission (submission/media/).

    PY=../flowavatar/.venv/bin/python
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_showcase.py figures    # result figures (needs a GPU only for z-space)
    $PY scripts/make_showcase.py examples                          # curated same-words/different-delivery replies
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_showcase.py voice      # Kokoro policy on/off samples
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_showcase.py faces      # face z-strip and sampler comparison
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_showcase.py turns      # live demo turns recorded as video (~23 GB)

Everything is read from runs/ (the experiment outputs), so the media match the reported numbers.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MEDIA = ROOT / "submission" / "media"
FIG = MEDIA / "figures"

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
# reference palette (light): categorical slots in fixed order, text inks, recessive chrome
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GRAY, GRAY_D = "#191919", "#666666", "#e6e6e6", "#c4c4c4", "#8a8a8a"


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
    })
    return plt


def rd_rows():
    with open(ROOT / "runs/rd/summary.csv") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def conflict_all():
    return {r["system"]: r for r in json.loads((ROOT / "runs/conflict/table.json").read_text()) if r["set"] == "all"}


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_present_vs_used(plt):
    """Dumbbell: emotion decodable from what the LLM receives vs emotion recoverable from its reply."""
    rd, conf = rd_rows(), conflict_all()
    probe = json.loads((ROOT / "runs/probe/ultravox.json").read_text())
    replies = json.loads((ROOT / "runs/conflict/replies.json").read_text())
    items = json.loads((ROOT / "runs/conflict/items.json").read_text())
    tags = replies["_tag_pred_labels"]
    seta = [it for it in items if it["set"] == "cremad"]
    head_acc = np.mean([tags[it["id"]] == it["emotion"] for it in seta if it["id"] in tags])
    c4 = np.mean([conf[f"bhaavsetu@gpsi_vib_C4{s}"]["recov"] for s in ("", "_s1", "_s2")])
    rows = [  # label, present (what the LLM is given), used (judge recoverability from the reply)
        ("Text only", 1 / 6, conf["text_only"]["recov"]),
        ("Ultravox (audio tokens)", probe["proj"]["emo_acc"], conf["ultravox"]["recov"]),
        ("Predicted tag (word)", head_acc, conf["tag_pred"]["recov"]),
        ("BhaavSetu, C = 4", float(rd["vib_C4"]["emo_acc"]), c4),
        ("BhaavSetu, C = 16", float(rd["vib_C16"]["emo_acc"]), conf["bhaavsetu@gpsi_vib_C16"]["recov"]),
        ("Oracle tag (teacher)", 1.0, conf["tag_oracle"]["recov"]),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (lab, p, u) in enumerate(rows):
        ax.plot([u, p], [i, i], color=GRAY, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([p], [i], s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=2,
                   label="emotion decodable from the LLM's input" if i == 0 else None)
        ax.scatter([u], [i], s=70, color=ORANGE, zorder=3, edgecolor="white", linewidth=2,
                   label="emotion recoverable from the LLM's reply" if i == 0 else None)
        ax.text(max(p, u) + 0.025, i, f"{p:.2f} → {u:.2f}", va="center", fontsize=9, color=INK2)
    ax.axvline(1 / 6, color=GRAY_D, ls=":", lw=1)
    ax.text(1 / 6 + 0.005, len(rows) - 0.45, "chance", fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0.1, 1.17)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("6-way emotion accuracy")
    ax.grid(axis="y", visible=False)
    ax.set_title("Present ≠ used: what reaches the LLM vs what shows in its reply")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.3), ncol=2, fontsize=9)
    fig.savefig(FIG / "present_vs_used.png")
    plt.close(fig)


def fig_conflict(plt):
    """Small multiples of the conflict-set metrics; BhaavSetu highlighted, C = 4 with 3-seed error bars."""
    conf = conflict_all()
    seeds = [conf[f"bhaavsetu@gpsi_vib_C4{s}"] for s in ("", "_s1", "_s2")]
    systems = [
        ("Text only", conf["text_only"], None, GRAY),
        ("Ultravox", conf["ultravox"], None, GRAY),
        ("Predicted tag", conf["tag_pred"], None, GRAY),
        ("BhaavSetu C = 1", conf["bhaavsetu@gpsi_vib_C1"], None, BLUE),
        ("BhaavSetu C = 4 (3 seeds)", None, seeds, BLUE),
        ("BhaavSetu C = 16", conf["bhaavsetu@gpsi_vib_C16"], None, BLUE),
        ("C = 4 + InfoNCE", conf["bhaavsetu@gpsi_vib_C4_nce"], None, BLUE),
        ("Oracle tag (teacher)", conf["tag_oracle"], None, GRAY_D),
    ]
    metrics = [("recov", "Recoverability ↑", "emotion recovered from reply (chance 0.17)", (0, 0.4)),
               ("approp", "Appropriateness ↑", "judge score, 1–5", (1, 5)),
               ("distinct", "Distinct replies ↑", "share of different replies per text", (0, 1.05))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    y = np.arange(len(systems))[::-1]
    for ax, (key, title, xl, lim) in zip(axes, metrics):
        for yi, (lab, row, sd, col) in zip(y, systems):
            if sd:
                vals = [r[key] for r in sd]
                v, e = float(np.mean(vals)), float(np.std(vals))
            else:
                v, e = row[key], None
            ax.barh(yi, v - lim[0], left=lim[0], height=0.62, color=col)
            if e is not None:
                ax.errorbar(v, yi, xerr=e, color=INK, capsize=3, lw=1.2)
            ax.text(v + (lim[1] - lim[0]) * 0.02 + (e or 0), yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_xlim(*lim)
        ax.set_title(title)
        ax.set_xlabel(xl, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].axvline(1 / 6, color=GRAY_D, ls=":", lw=1)
    axes[0].set_yticks(y, [s[0] for s in systems])
    fig.suptitle("Conflict set (282 items, Qwen2.5-7B judge): same words, six deliveries", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", y=1.04)
    fig.savefig(FIG / "conflict_metrics.png")
    plt.close(fig)


def _test_z(vae):
    from bhaavsetu.data.posteriors import all_posteriors

    post = all_posteriors(str(ROOT / vae))
    idx = [i for i, s in enumerate(post["split"]) if s == "test"]
    mu = post["mu"][idx].float().numpy()
    return mu, [post["emotion"][i] for i in idx], [post["speaker"][i] for i in idx]


def _project(mu):
    from sklearn.decomposition import PCA

    keep = mu.std(0) > 0.05  # active dimensions only
    return PCA(2, random_state=0).fit_transform((mu[:, keep] - mu[:, keep].mean(0)) / mu[:, keep].std(0))


def fig_zspace(plt):
    """z of unseen test speakers: one small multiple per emotion, and speaker identity with vs without s."""
    mu, emo, spk = _test_z("runs/vae/vib_C16/ckpt.pt")
    xy = _project(mu)
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.4), sharex=True, sharey=True)
    for ax, e in zip(axes, EMOTIONS):
        on = np.array([x == e for x in emo])
        ax.scatter(xy[~on, 0], xy[~on, 1], s=5, color=GRAY, alpha=0.5, linewidth=0)
        ax.scatter(xy[on, 0], xy[on, 1], s=8, color=BLUE, linewidth=0)
        ax.set_title(e, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.08)
    fig.suptitle("z (C = 16) of 738 clips from 9 unseen speakers, first two principal components",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.08)
    fig.savefig(FIG / "zspace_emotion.png")
    plt.close(fig)

    # speaker leakage, as measured in rd_curve.cosine_gaps: pairs with different emotions, same vs other speaker
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (vae, title) in zip(axes, [("runs/vae/vib_C16/ckpt.pt", "with speaker reference s"),
                                       ("runs/vae/nos_C16/ckpt.pt", "without s (ablation)")]):
        mu, emo, spk = _test_z(vae)
        f = mu - mu.mean(0)
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
        emo, spk = np.array(emo), np.array(spk)
        i, j = rng.integers(0, len(f), 200_000), rng.integers(0, len(f), 200_000)
        k = (i != j) & (emo[i] != emo[j])
        cos, same = (f[i[k]] * f[j[k]]).sum(1), spk[i[k]] == spk[j[k]]
        bins = np.linspace(-1, 1, 41)
        for m, col, lab in ((~same, GRAY_D, "different speakers"), (same, ORANGE, "same speaker")):
            ax.hist(cos[m], bins=bins, density=True, histtype="step", lw=2, color=col, label=lab)
            ax.axvline(cos[m].mean(), color=col, ls=":", lw=1.2)
        gap = cos[same].mean() - cos[~same].mean()
        ax.text(0.03, 0.92, f"gap = {gap:.2f}", transform=ax.transAxes, fontsize=10, color=INK)
        ax.set_title(title)
        ax.set_xlabel("cosine similarity of z, pairs with different emotions")
    axes[0].set_ylabel("density")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    fig.suptitle("Speaker identity in z (C = 16, 9 unseen speakers): the reference s keeps it out",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.05)
    fig.savefig(FIG / "zspace_speaker.png")
    plt.close(fig)


def fig_rq4(plt):
    """Speed vs fidelity of the face sampler: guided teacher vs 1-step reflow student."""
    with open(ROOT / "runs/face/summary.csv") as f:
        rows = list(csv.DictReader(f))
    teach = sorted([r for r in rows if r["model"] == "face_vib_C4" and r["s_z"] == "2.0"], key=lambda r: int(r["steps"]))
    stud = sorted([r for r in rows if r["model"] == "face_vib_C4_reflow"], key=lambda r: int(r["steps"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for series, col, lab in ((teach, GRAY_D, "guided teacher"),
                             (stud, BLUE, "reflow student")):
        x = [float(r["ms_per_window"]) for r in series]
        yv = [float(r["latent_mse"]) for r in series]
        ax.plot(x, yv, color=col, lw=2, zorder=2)
        ax.scatter(x, yv, s=60, color=col, edgecolor="white", linewidth=2, zorder=3, label=lab)
        dy = 9 if col == GRAY_D else -15  # teacher labels above its points, student labels below
        for r, xi, yi in zip(series, x, yv):
            ax.annotate(f"{r['steps']} step{'s' if r['steps'] != '1' else ''} · acc {float(r['emo_acc']):.2f}",
                        (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    ax.set_xlim(1.4, 60)
    ax.set_ylim(0.54, 1.0)
    ax.set_xlabel("ms per 8-frame window (320 ms of video), A6000")
    ax.set_ylabel("latent MSE to ground truth ↓")
    ax.set_title("RQ4: one reflow step is faster and closer to ground truth")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(FIG / "rq4_speed_fidelity.png")
    plt.close(fig)


def fig_voice(plt):
    """Kokoro policy on vs off: duration and median F0 per target emotion (12 sentences each)."""
    rows = json.loads((ROOT / "runs/voice/rows.json").read_text())

    def mean(pol, tgt, k):
        return float(np.mean([r[k] for r in rows if r["policy"] == pol and r["target"] == tgt]))

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    y = np.arange(len(EMOTIONS))[::-1]
    for ax, (k, title, unit) in zip(axes, [("dur_s", "Duration", "seconds"), ("f0_med_hz", "Median F0", "Hz")]):
        for yi, e in zip(y, EMOTIONS):
            off, on = mean("off", e, k), mean("on", e, k)
            ax.plot([off, on], [yi, yi], color=GRAY, lw=2, zorder=1)
            ax.scatter([off], [yi], s=55, color=GRAY_D, zorder=3, edgecolor="white", linewidth=2,
                       label="policy off" if yi == y[0] else None)
            ax.scatter([on], [yi], s=55, color=BLUE, zorder=3, edgecolor="white", linewidth=2,
                       label="policy on" if yi == y[0] else None)
        ax.set_title(title)
        ax.set_xlabel(unit)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, EMOTIONS)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    fig.suptitle("Agent voice: the z_agent policy moves Kokoro's prosody", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", y=1.05)
    fig.savefig(FIG / "voice_policy.png")
    plt.close(fig)


def _f(r, k):
    return float(r[k]) if r.get(k) not in (None, "") else np.nan


def fig_rd(plt):
    """RQ1: emotion probe, speaker leakage and distortion against the measured rate of z."""
    rd = rd_rows()
    fams = [("vib", "β-VAE + VIB (used downstream)", BLUE), ("unsup", "β-VAE, unsupervised", ORANGE),
            ("nos", "no speaker reference s", AQUA)]
    refs = [("ref_wavlm_L9", "raw WavLM-L9"), ("ref_prosody", "74-d prosody"), ("text_only", "chance")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, k, title in zip(axes, ["emo_acc", "spk_acc", "prosody_mse"],
                            ["Emotion probe, unseen speakers ↑", "Speaker-ID probe (leakage) ↓",
                             "Prosody reconstruction MSE ↓"]):
        for fam, lab, col in fams:
            rs = sorted([r for r in rd.values() if r["family"] == fam and r["seed"] == "0"], key=lambda r: _f(r, "rate"))
            x, y = [_f(r, "rate") for r in rs], [_f(r, k) for r in rs]
            ax.plot(x, y, color=col, lw=2, zorder=2)
            ax.scatter(x, y, s=40, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=lab)
            for C in ("2.0", "8.0"):  # 3-seed mean ± std where we have seeds
                g = [_f(r, k) for r in rd.values() if r["family"] == fam and r["C"] == C]
                if len(g) > 1:
                    rate = np.mean([_f(r, "rate") for r in rd.values() if r["family"] == fam and r["C"] == C])
                    ax.errorbar(rate, np.mean(g), yerr=np.std(g), color=col, capsize=3, lw=1.2, zorder=2)
        if k != "prosody_mse":
            for name, lab in refs:
                v = _f(rd[name], k)
                ax.axhline(v, color=GRAY_D, ls="--", lw=1, zorder=1)
                left = k == "spk_acc"  # the clear side of each panel
                ax.text(0.42 if left else 38, v, lab, fontsize=8, color=INK2, va="bottom",
                        ha="left" if left else "right")
        ax.set_xscale("log")
        ax.set_xlim(0.4, 40)
        ax.set_xlabel("rate of z, E[KL] (nats / utterance)")
        ax.set_title(title, fontsize=10.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.2), ncol=3, fontsize=9)
    fig.suptitle("RQ1: half a nat matches the prosody vector; the speaker reference keeps identity out of z",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.04)
    fig.savefig(FIG / "rd_curve.png")
    plt.close(fig)


def fig_budget(plt):
    """RQ3: judge-free nats of delivery reflected in the reply, per capacity of z."""
    ce = json.loads((ROOT / "runs/llm_ce/summary.json").read_text())
    Cs = [1, 4, 16]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for suffix, lab, col in (("", "one test clip per delivery (as in the demo)", BLUE),
                             ("/prototype", "z = emotion prototype (encoder noise removed)", ORANGE)):
        rs = [ce[f"bhaavsetu@gpsi_vib_C{c}{suffix}"] for c in Cs]
        y = [r["I_hat_nats"] for r in rs]
        ax.errorbar(Cs, y, yerr=[r["I_hat_se"] for r in rs], color=col, lw=2, capsize=3, zorder=2)
        ax.scatter(Cs, y, s=50, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=lab)
    seeds = [ce[f"bhaavsetu@gpsi_vib_C4{s}"]["I_hat_nats"] for s in ("", "_s1", "_s2")]
    ax.scatter([4.35] * 3, seeds, s=14, color=BLUE, alpha=0.6, zorder=3)
    ax.annotate("3 seeds", (4.35, min(seeds)), xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK2)
    for v, lab in ((ce["tag_oracle"]["I_hat_nats"], "teacher (told the emotion in words)"),
                   (np.log(6), "log 6: all emotion information")):
        ax.axhline(v, color=GRAY_D, ls="--", lw=1)
        ax.text(0.85, v + 0.03, lab, fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(Cs, [f"C = {c}" for c in Cs])
    ax.set_xlim(0.8, 24)
    ax.set_ylim(0, 2.0)
    ax.set_ylabel("Î(reply; delivery | text), nats")
    ax.set_title("RQ3: the frozen LLM reflects a small, growing share of z")
    ax.legend(loc="center right", fontsize=8.5, bbox_to_anchor=(1.0, 0.55))
    fig.savefig(FIG / "rq3_budget.png")
    plt.close(fig)


def _log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def fig_training(plt):
    """Training curves of the three trained stages (seed-0 runs)."""
    import matplotlib

    ramp = matplotlib.colormaps["Blues"]
    Cs = ["0.5", "1", "2", "4", "8", "16", "32"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    ax = axes[0]
    for i, C in enumerate(Cs):
        r = _log(ROOT / f"runs/vae/vib_C{C}/log.csv")
        x, y = [int(q["step"]) for q in r], [float(q["kl"]) for q in r]
        ax.plot(x, y, color=ramp(0.35 + 0.6 * i / (len(Cs) - 1)), lw=2)
        ax.text(x[-1] + 80, y[-1], f"C={C}", fontsize=7.5, color=INK2, va="center")
    ax.set_yscale("log")
    ax.set_xlim(0, 4700)
    ax.set_title("Stage 1 (q_φ): KL locks onto C", fontsize=10.5)
    ax.set_ylabel("KL(q_φ ‖ N(0, I)), nats")
    ax = axes[1]
    for i, C in enumerate(["1", "4", "16"]):
        r = _log(ROOT / f"runs/stage2/gpsi_vib_C{C}/log.csv")
        x, y = [int(q["step"]) for q in r], [float(q["ce"]) for q in r]
        col = ramp(0.45 + 0.25 * i)
        ax.plot(x, y, color=col, lw=0.8, alpha=0.35)
        ax.plot(x, _smooth(y), color=col, lw=2, label=f"C = {C}")
    ax.set_title("Stage 2 (g_ψ): reply cross-entropy", fontsize=10.5)
    ax.set_ylabel("next-token CE, nats / token")
    ax.legend(fontsize=8.5, loc="upper right")
    ax = axes[2]
    for name, lab, col in (("face_noz", "no-z control", GRAY_D), ("face_vib_C4", "z-model, C = 4", BLUE)):
        r = _log(ROOT / f"runs/face/{name}/log.csv")
        x, y = [int(q["step"]) for q in r], [float(q["loss"]) for q in r]
        ax.plot(x, _smooth(y), color=col, lw=2, label=lab)
    ax.set_title("Stage 3 (face): velocity loss ℓ_style", fontsize=10.5)
    ax.set_ylabel("rectified-flow MSE")
    ax.legend(fontsize=8.5, loc="upper right")
    ax = axes[3]
    r = _log(ROOT / "runs/face/face_vib_C4_reflow/log.csv")
    ax.plot([int(q["step"]) for q in r], [float(q["loss"]) for q in r], color=BLUE, lw=2)
    ax.set_title("RQ4: reflow student, 1-step target", fontsize=10.5)
    ax.set_ylabel("MSE to teacher's straight path")
    for ax in axes:
        ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def cmd_figures(_):
    FIG.mkdir(parents=True, exist_ok=True)
    plt = style()
    for f in (fig_rd, fig_budget, fig_training, fig_present_vs_used, fig_conflict, fig_rq4, fig_voice, fig_zspace):
        f(plt)
        print("wrote", f.__name__)


# ---------------------------------------------------------------------------
# curated text examples
# ---------------------------------------------------------------------------
def cmd_examples(args):
    items = json.loads((ROOT / "runs/conflict/items.json").read_text())
    replies = json.loads((ROOT / "runs/conflict/replies.json").read_text())
    systems = [("text_only", "Text only"), ("ultravox", "Ultravox"), ("bhaavsetu@gpsi_vib_C16", "BhaavSetu C = 16"),
               ("tag_oracle", "Oracle tag (teacher)")]
    groups = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    out = ["# Same words, different delivery: curated conflict-set replies", "",
           "Generated by `scripts/make_showcase.py examples` from `runs/conflict/replies.json` (greedy decoding).",
           "Groups are chosen by a fixed rule, not by hand: for each group, the number of distinct BhaavSetu",
           "replies across the six deliveries; the groups listed are the top ones of each set plus the median one.", ""]

    def n_distinct(g):
        return len({replies["bhaavsetu@gpsi_vib_C16"].get(it["id"], "") for it in groups[g]})

    chosen = []
    for st in ("cremad", "heldout"):
        gs = sorted({it["group"] for it in items if it["set"] == st}, key=lambda g: (-n_distinct(g), g))
        chosen += gs[: args.top] + [gs[len(gs) // 2]]
    for g in chosen:
        its = sorted(groups[g], key=lambda it: EMOTIONS.index(it["emotion"]))
        first = its[0]
        src = (f"real audio, test speaker {first['speaker']}" if first["set"] == "cremad"
               else f"held-out text, z from test speaker {first['speaker']}")
        out += [f"## \"{first['text']}\" ({src}; {n_distinct(g)} distinct BhaavSetu replies)", "",
                "| delivery | " + " | ".join(s[1] for s in systems if s[0] != "ultravox" or first["set"] == "cremad")
                + " |", "|---" * (1 + sum(1 for s in systems if s[0] != "ultravox" or first["set"] == "cremad"))
                + "|"]
        for it in its:
            cells = [replies[k].get(it["id"], "—").replace("|", "/") for k, _ in systems
                     if k != "ultravox" or first["set"] == "cremad"]
            out.append(f"| {it['emotion']} | " + " | ".join(cells) + " |")
        out.append("")
    p = ROOT / "reports/results/showcase_examples.md"
    p.write_text("\n".join(out))
    print("wrote", p, "groups:", chosen)


# ---------------------------------------------------------------------------
# media helpers
# ---------------------------------------------------------------------------
def to_mp3(pcm, sr, path):
    """int16 or float PCM -> mono mp3 via ffmpeg."""
    pcm = np.asarray(pcm)
    if pcm.dtype != np.int16:
        pcm = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-",
                    "-codec:a", "libmp3lame", "-q:a", "5", str(path)], input=pcm.tobytes(), check=True)


def cmd_voice(_):
    from demo import voice
    from demo.affect import agent_policy

    out = MEDIA / "audio"
    out.mkdir(parents=True, exist_ok=True)
    text = "That is exactly what happened."
    for e in [x for x in EMOTIONS if x != "neutral"]:  # neutral is the policy-off voice
        on = agent_policy({"emotion": e, "probs": {e: 0.8}}, "mirror")
        to_mp3(voice.synth(text, on), 24000, out / f"voice_{e}_on.mp3")
        print("voice", e, f"speed={on['tts_speed']:.2f}")
    to_mp3(voice.synth(text, agent_policy(None)), 24000, out / "voice_policy_off.mp3")


# ---------------------------------------------------------------------------
# face media (GPU)
# ---------------------------------------------------------------------------
FACE_TEACHER, FACE_STUDENT = "runs/face/face_vib_C4/ckpt.pt", "runs/face/face_vib_C4_reflow/ckpt.pt"


def _decode(vae, mu, sd, lat):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(lat), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = vae.decode(lat[i: i + 64] * sd + mu).clamp(-1, 1)
            out.append(((x.float().permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
    return np.concatenate(out)


def cmd_faces(_):
    import torch

    from bhaavsetu.data.posteriors import all_posteriors
    from bhaavsetu.eval.face import generate_clip
    from bhaavsetu.train.stage3_face import FaceData, load_face_model
    from demo import voice
    from demo.affect import agent_policy
    from demo.face_worker import ZFaceWorker

    plt = style()
    FIG.mkdir(parents=True, exist_ok=True)
    # (1) one agent utterance, the demo's 1-step face, z_agent = each emotion's prototype, fixed noise seed
    w = ZFaceWorker(str(ROOT / FACE_STUDENT))
    pcm = voice.synth("That is exactly what happened.", agent_policy(None)).astype(np.float32) / 32768
    faces = {}
    for e in EMOTIONS:
        fr = []
        w.generate(pcm, 24000, lambda st, f: fr.append(f), z=w.agent_z(e), steps=1, seed=1234)
        faces[e] = np.concatenate(fr)
    n = min(len(f) for f in faces.values())
    ts = np.linspace(4, n - 5, 6).astype(int)
    fig, axes = plt.subplots(len(EMOTIONS), len(ts) + 1, figsize=(8.6, 8.4), layout="constrained")
    for i, e in enumerate(EMOTIONS):
        for j, t in enumerate(ts):
            ax = axes[i, j]
            ax.imshow(faces[e][t])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{t / 25:.1f} s", fontsize=9, fontweight="normal", loc="center")
        d = np.abs(faces[e][:n].astype(float) - faces["neutral"][:n].astype(float)).mean(-1).mean(0)
        ax = axes[i, -1]
        ax.imshow(d, cmap="Blues", vmin=0, vmax=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"mean {d.mean():.1f}", fontsize=9, color=INK, labelpad=2)
        axes[i, 0].set_ylabel(e, fontsize=10, color=INK)
    axes[0, -1].set_title("|Δ vs neutral|", fontsize=9, fontweight="normal", loc="center")
    fig.suptitle("Same agent audio, z_agent swapped: the 1-step face barely moves (mean |Δ| in 0–255 pixels)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(FIG / "face_z_strip.png")
    plt.close(fig)
    print("face_z_strip", {e: round(float(np.abs(faces[e][:n].astype(float) - faces["neutral"][:n]).mean()), 2)
                           for e in EMOTIONS})

    # (2) one validation clip with its own audio and z: ground truth vs teacher (4 / 1 steps) vs reflow (1 step)
    post = all_posteriors(str(ROOT / "runs/vae/vib_C4/ckpt.pt"))
    val = FaceData("val", post)
    c = next(k for k in range(val.n) if val.emotion[k] == "angry" and len(val.lat[k]) >= 60)
    teacher, _ = load_face_model(str(ROOT / FACE_TEACHER))
    student, _ = load_face_model(str(ROOT / FACE_STUDENT))
    rows = [("ground truth", val.lat[c].float()),
            ("teacher, 4 steps", generate_clip(teacher, val, c, val.mu[c], 4, 2.0, seed=c, s_audio=2.0)),
            ("teacher, 1 step", generate_clip(teacher, val, c, val.mu[c], 1, 2.0, seed=c, s_audio=2.0)),
            ("reflow, 1 step", generate_clip(student, val, c, val.mu[c], 1, 1.0, seed=c, s_audio=1.0))]
    imgs = [(lab, _decode(w.vae, w.mu, w.sd, lat)) for lab, lat in rows]
    n = min(len(x) for _, x in imgs)
    ts = np.linspace(2, n - 3, 7).astype(int)
    fig, axes = plt.subplots(len(imgs), len(ts), figsize=(8.6, 5.4))
    for i, (lab, x) in enumerate(imgs):
        for j, t in enumerate(ts):
            axes[i, j].imshow(x[t])
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(f"{t / 25:.1f} s", fontsize=9, fontweight="normal", loc="center")
        axes[i, 0].set_ylabel(lab, fontsize=9.5, color=INK)
    fig.suptitle(f"Validation clip {val.clips[c]['clip']} (angry), generated from its own audio and z",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.0)
    fig.savefig(FIG / "face_samplers.png")
    plt.close(fig)
    print("face_samplers", val.clips[c]["clip"])
    del torch


# ---------------------------------------------------------------------------
# live demo turns, recorded from the WebSocket loop and rendered as captioned videos
# ---------------------------------------------------------------------------
def _font(size, bold=False):
    import matplotlib
    from PIL import ImageFont

    f = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(f), size)


def _wrap(draw, text, font, width):
    lines, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


MODE_NAMES = {"text": "Text only (cascade, no delivery)", "ultravox": "Ultravox (audio end to end)",
              "tag": "Emotion tag (q_φ head → word)", "bhaavsetu": "BhaavSetu (z → soft prompts)"}


def _panel(face, rec, phase):
    """640x360 frame: face on the left, what the system heard and said on the right."""
    from PIL import Image, ImageDraw

    W, H, S = 640, 360, 300
    im = Image.new("RGB", (W, H), "white")
    im.paste(face.resize((S, S), Image.LANCZOS), (20, 30))
    d = ImageDraw.Draw(im)
    x, y, tw = 340, 26, 280
    d.text((x, y), MODE_NAMES[rec["mode"]], font=_font(14, True), fill=INK)
    y += 30
    d.text((x, y), f"User ({rec['emotion']} reading, unseen speaker):", font=_font(12, True), fill=INK2)
    y += 18
    for ln in _wrap(d, f"“{rec['transcript']}”", _font(13), tw):
        d.text((x, y), ln, font=_font(13), fill=INK)
        y += 17
    y += 6
    if rec["mode"] in ("tag", "bhaavsetu"):
        d.text((x, y), f"q_φ reads: {rec['read']} (p = {rec['p_read']:.2f}), {rec['kl']:.0f} nats",
               font=_font(12), fill=INK2)
        y += 17
        d.text((x, y), f"agent policy: {rec['agent']}, voice speed {rec['tts_speed']:.2f}", font=_font(12), fill=INK2)
        y += 17
    else:
        d.text((x, y), "delivery not used by the agent's voice/face", font=_font(12), fill=INK2)
        y += 17
    if phase == "agent":
        y += 10
        d.text((x, y), "Agent:", font=_font(12, True), fill=INK2)
        y += 18
        for ln in _wrap(d, rec["reply"], _font(13), tw)[:8]:
            d.text((x, y), ln, font=_font(13), fill=BLUE)
            y += 17
    else:
        d.text((20, 336), "▶ user speaking", font=_font(12, True), fill=ORANGE)
    return im


def _record_turn(ws, mode, sentence, emotion):
    import base64

    ws.send_json({"type": "settings", "mode": mode, "avatar": "flowavatar", "policy": "empathic", "face_steps": 1})
    ws.send_json({"type": "reset"})
    ws.send_json({"type": "play_clip", "sentence": sentence, "emotion": emotion})
    rec = {"mode": mode, "emotion": emotion, "tts": [], "frames": []}
    done = lat = False
    while True:
        m = ws.receive_json()
        t = m["type"]
        if t == "user_audio":
            rec["clip"], rec["user_pcm"] = m["clip"], np.frombuffer(base64.b64decode(m["audio"]), np.int16)
        elif t == "affect":
            rec.update(read=m["emotion"], p_read=m["probs"][m["emotion"]], kl=m["kl_nats"],
                       agent=m["policy"]["agent_emotion"], tts_speed=m["policy"]["tts_speed"])
        elif t == "user_transcript":
            rec["transcript"] = m["text"]
        elif t == "tts_audio":
            rec["tts"].append(np.frombuffer(base64.b64decode(m["audio"]), np.int16))
        elif t == "avatar_frame":
            rec["frames"].append(base64.b64decode(m["jpg"]))
        elif t == "assistant_done":
            rec["reply"], done = m["text"], True
        elif t == "latency" and done:
            rec["latency_ms"], lat = m["ms"], True
        elif t == "error":
            raise RuntimeError(m["message"])
        # frames per TTS chunk are max(round(seconds * 25), 8) (demo/face_worker.py)
        want = sum(max(int(round(len(x) / 24000 * 25)), 8) for x in rec["tts"])
        if lat and len(rec["frames"]) >= want:
            return rec


def _render_turn(rec, portrait, out):
    import io

    from PIL import Image

    from demo.face_worker import portrait_info

    p = portrait_info()
    base = Image.open(portrait).convert("RGB")
    stem = out / f"{rec['mode']}_{rec['emotion']}"
    user = rec["user_pcm"]
    agent = np.concatenate(rec["tts"]) if rec["tts"] else np.zeros(0, np.int16)
    to_mp3(user, 16000, out / f"user_{rec['emotion']}.mp3")
    # audio track: user clip (resampled to 24 kHz by ffmpeg), 0.3 s gap, agent reply
    tmp = stem.with_suffix(".wav")
    gap = np.zeros(int(0.3 * 24000), np.int16)
    import librosa

    user24 = (librosa.resample(user.astype(np.float32) / 32768, orig_sr=16000, target_sr=24000) * 32767).astype(np.int16)
    track = np.concatenate([user24, gap, agent])
    import soundfile as sf

    sf.write(tmp, track, 24000)
    n_user = int(round((len(user24) + len(gap)) / 24000 * 25))
    frames = []
    still = _panel(base, rec, "user")
    frames += [still] * n_user
    for jpg in rec["frames"]:
        crop = Image.open(io.BytesIO(jpg)).convert("RGB").resize((round(p["side"]), round(p["side"])), Image.LANCZOS)
        face = base.copy()
        face.paste(crop, (p["x0"], p["y0"]))
        frames.append(_panel(face, rec, "agent"))
    vid = stem.with_suffix(".mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "25",
           "-i", "-", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-c:a", "aac",
           "-b:a", "64k", "-shortest", str(vid)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.asarray(f).tobytes())
    proc.stdin.close()
    proc.wait()
    tmp.unlink()
    # poster frame (mid-reply) for inline display
    frames[min(len(frames) - 1, n_user + len(rec["frames"]) // 2)].save(stem.with_suffix(".jpg"), quality=88)
    return vid


def cmd_turns(args):
    import os

    os.environ.setdefault("DEMO_LLM", "1")
    from starlette.testclient import TestClient

    from demo import server
    from demo.face_worker import PORTRAIT_PNG

    out = MEDIA / "turns"
    out.mkdir(parents=True, exist_ok=True)
    server.random.seed(args.seed)  # which read-correctly clip is replayed
    meta = {}
    with TestClient(server.app).websocket_connect("/ws") as ws:
        for emo in args.emotions:
            for mode in args.modes:
                server.random.seed(f"{args.seed}-{emo}")  # same clip for every mode of one emotion
                rec = _record_turn(ws, mode, args.sentence, emo)
                _render_turn(rec, PORTRAIT_PNG, out)
                meta[f"{mode}/{emo}"] = {k: rec[k] for k in ("clip", "transcript", "read", "p_read", "kl", "agent",
                                                             "tts_speed", "reply", "latency_ms") if k in rec}
                meta[f"{mode}/{emo}"]["frames"] = len(rec["frames"])
                print(f"[{mode:9s}] {emo:6s} clip={rec['clip']} read={rec.get('read')} -> {rec['reply']}", flush=True)
    (out / "turns.json").write_text(json.dumps({"gpsi": server.CONFIG["GPSI"], "face": server.CONFIG["FACE"],
                                                "sentence": args.sentence, "turns": meta}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("figures")
    ex = sub.add_parser("examples")
    ex.add_argument("--top", type=int, default=2)
    sub.add_parser("voice")
    sub.add_parser("faces")
    tu = sub.add_parser("turns")
    tu.add_argument("--sentence", default="TIE")
    tu.add_argument("--emotions", nargs="*", default=["angry", "happy", "sad"])
    tu.add_argument("--modes", nargs="*", default=["text", "ultravox", "tag", "bhaavsetu"])
    tu.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"figures": cmd_figures, "examples": cmd_examples, "voice": cmd_voice, "faces": cmd_faces,
     "turns": cmd_turns}[args.cmd](args)


if __name__ == "__main__":
    main()
