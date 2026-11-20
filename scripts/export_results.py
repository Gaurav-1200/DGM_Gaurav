"""Copy result tables from runs/ (gitignored) into reports/ and draw the RQ3 budget + training figures.

    python scripts/export_results.py

reports/results/: rd_summary.csv, conflict_table.{md,json}, conflict_examples.md, face_summary.csv,
                  ultravox_probe.json
reports/figures/: rq3_budget.png (per-consumer information budget), training_curves.png
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RES, FIG = Path("reports/results"), Path("reports/figures")
COPIES = {
    "runs/rd/summary.csv": "rd_summary.csv",
    "runs/conflict/table.md": "conflict_table.md",
    "runs/conflict/table.json": "conflict_table.json",
    "runs/conflict/examples.md": "conflict_examples.md",
    "runs/face/summary.csv": "face_summary.csv",
    "runs/probe/ultravox.json": "ultravox_probe.json",
    "runs/llm_ce/summary.json": "llm_ce_summary.json",
    "runs/voice/table.md": "voice_policy_table.md",
    "runs/voice/summary.json": "voice_policy_summary.json",
}


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def rd_table():
    """Markdown version of the RQ1 summary (seed-0 runs; seeds aggregated as mean +- std)."""
    rd = Path("runs/rd/summary.csv")
    if not rd.exists():
        return
    order = {"reference": 0, "unsup": 1, "vib": 2, "nos": 3, "adv": 4}
    rows = sorted(read_csv(rd), key=lambda r: (order.get(r["family"], 9), float(r["C"] or 0), r["seed"] or ""))
    f = lambda v, n=3: f"{float(v):.{n}f}" if v not in ("", None) else "–"  # noqa: E731
    out = ["| run | C | rate (nats) | active dims | prosody MSE ↓ | emotion probe ↑ | emotion head | speaker-ID ↓ |"
           " emo cos-gap ↑ | spk cos-gap ↓ |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["family"] != "reference" and r["seed"] not in ("0", ""):
            continue
        out.append(f"| {r['name']} | {r['C'] or '–'} | {f(r['rate'], 2) if r['rate'] else '–'} | {r['active'] or '–'} | "
                   f"{f(r['prosody_mse'])} | {f(r['emo_acc'])} | {f(r.get('emo_head_acc', ''))} | {f(r['spk_acc'])} | "
                   f"{f(r['emo_cos_gap'])} | {f(r['spk_cos_gap'])} |")
    seeds = {}
    for r in rows:
        if r["family"] in ("unsup", "vib") and r["C"] in ("2.0", "8.0"):
            seeds.setdefault((r["family"], r["C"]), []).append(r)
    if any(len(v) > 1 for v in seeds.values()):
        out += ["", "| family | C | n seeds | emotion probe (mean ± std) | speaker-ID (mean ± std) |", "|---|---:|---:|---:|---:|"]
        for (fam, C), g in sorted(seeds.items()):
            e = np.array([float(x["emo_acc"]) for x in g])
            sp = np.array([float(x["spk_acc"]) for x in g])
            out.append(f"| {fam} | {C} | {len(g)} | {e.mean():.3f} ± {e.std():.3f} | {sp.mean():.3f} ± {sp.std():.3f} |")
    (RES / "rd_table.md").write_text("\n".join(out) + "\n")
    print("wrote", RES / "rd_table.md")


def budget_figure():
    """RQ3: one z bus, several consumers. Each consumer's 'use' of z vs the rate C it was trained at."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    drew = False
    ce = Path("runs/llm_ce/summary.json")
    if ce.exists():
        r = json.loads(ce.read_text())
        pts = sorted((v["C"], v["I_hat_nats"], v["I_hat_se"]) for k, v in r.items() if re.fullmatch(r"bhaavsetu@gpsi_vib_C[\d.]+", k))
        if pts:
            C, I, se = zip(*pts)
            ax2.errorbar(C, I, yerr=se, fmt="s-", color="#d9534f", lw=2, capsize=3, label="LLM + g_ψ(z)")
            ax2.plot(C, C, color="#bbb", lw=1, ls=":", label="rate of z (upper bound)")
        ax2.axhline(r["tag_oracle"]["I_hat_nats"], color="#2e7d32", ls="--", lw=1,
                    label="LLM told the emotion (teacher)")
        ax2.axhline(np.log(6), color="#999", ls="-.", lw=1, label="log 6 (all emotion information)")
        ax2.set_xscale("log")
        ax2.set_ylim(0, 2.0)
        ax2.set_xlabel("capacity of z  (nats / utterance)")
        ax2.set_ylabel("Î(reply; delivery | text)  (nats)")
        ax2.set_title("nats of delivery the LLM's replies reflect (held-out texts)", fontsize=10)
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7)
    rd = Path("runs/rd/summary.csv")
    if rd.exists():
        rows = [r for r in read_csv(rd) if r["family"] == "vib" and r["seed"] in ("0", "")]
        rows.sort(key=lambda r: float(r["rate"]))
        ax.plot([float(r["rate"]) for r in rows], [float(r["emo_acc"]) for r in rows], "o-", color="#555",
                label="linear probe on z (information present)")
        drew = True
    tab = Path("runs/conflict/table.json")
    if tab.exists():
        t = [r for r in json.loads(tab.read_text()) if r["set"] == "all"]
        pts = []
        for r in t:
            m = re.fullmatch(r"bhaavsetu@gpsi_vib_C([\d.]+)", r["system"])
            if m:  # the C sweep only; seed / contrastive variants are reported in the tables
                pts.append((float(m.group(1)), r["recov"]))
        if pts:
            pts.sort()
            ax.plot(*zip(*pts), "s-", color="#d9534f", lw=2, label="LLM via g_ψ: emotion recoverable from reply")
            drew = True
        for r in t:
            if r["system"] in ("text_only", "tag_oracle", "tag_pred"):
                style = {"text_only": ("#999", "-."), "tag_oracle": ("#2e7d32", "--"), "tag_pred": ("#e69f00", ":")}
                c, ls = style[r["system"]]
                ax.axhline(r["recov"], color=c, ls=ls, lw=1, label=f"LLM {r['system']}")
    face = Path("runs/face/summary.csv")
    if face.exists():
        pts = []
        for r in read_csv(face):
            if r["model"].startswith("face_vib_C") and "reflow" not in r["model"] and r["steps"] == "4" and r["s_z"] == "1.0":
                pts.append((float(r["model"].rsplit("_C", 1)[1]), float(r["follow_z"])))
        if pts:
            pts.sort()
            ax.plot(*zip(*pts), "^-", color="#1f6fb4", lw=2, label="face: follows swapped z (controllability)")
            drew = True
    if not drew:
        return
    ax.set_xscale("log")
    ax.set_xlabel("capacity of z  (nats / utterance)")
    ax.set_ylabel("accuracy (6-way, chance = 0.167)")
    ax.set_title("RQ3: how much of the z bus does each consumer use?", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "rq3_budget.png", dpi=160)
    print("wrote", FIG / "rq3_budget.png")


def training_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for d in sorted(Path("runs/vae").glob("vib_C*/log.csv")):
        if "_s" in d.parent.name:
            continue
        r = read_csv(d)
        axes[0].plot([int(x["step"]) for x in r], [float(x["kl"]) for x in r], label=d.parent.name)
    axes[0].set_title("stage 1: KL tracks the capacity target C", fontsize=10)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("KL (nats)")
    for d in sorted(Path("runs/stage2").glob("*/log.csv")):
        r = read_csv(d)
        axes[1].plot([int(x["step"]) for x in r], [float(x["ce"]) for x in r], label=d.parent.name)
    axes[1].set_title("stage 2: g_ψ next-token CE on teacher replies", fontsize=10)
    axes[1].set_xlabel("step")
    for d in sorted(Path("runs/face").glob("*/log.csv")):
        r = read_csv(d)
        axes[2].plot([int(x["step"]) for x in r], [float(x["loss"]) for x in r], label=d.parent.name)
    axes[2].set_title("stage 3: face rectified-flow velocity loss", fontsize=10)
    axes[2].set_xlabel("step")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=150)
    print("wrote", FIG / "training_curves.png")


def main():
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for src, dst in COPIES.items():
        if Path(src).exists():
            shutil.copy(src, RES / dst)
            print("copied", src, "->", RES / dst)
    rd_table()
    budget_figure()
    training_figure()


if __name__ == "__main__":
    main()
