"""Evaluation harness driver.

    python -m bhaavsetu.eval.run --pred gt            --manifest data/manifests/expresso_read_test.jsonl
    python -m bhaavsetu.eval.run --pred runs/cascade_test --manifest data/manifests/expresso_read_test.jsonl

`--pred gt` scores the ground-truth 16 kHz audio as if it were the prediction (the ceiling row of
Table 0) and caches every judge output under data/cache/judge_gt/<id>.json. `--pred DIR` expects
DIR/<id>.wav (any sample rate; resampled to 16 kHz here).

Judge contract (bhaavsetu/eval/<judge>.py):
    load(device)                     optional, called once before the first score()
    score(pred_wav16, ref) -> dict   scalars (int/float/str/bool) -> metrics.csv
                                     lists/arrays                 -> per-utterance json only
    ref = {
      "row":      manifest row (id, text, speaker, style, emotion_coarse, dur, wav16, ...),
      "gt_wav16": ground-truth / user audio of this utterance, 16 kHz float32,
      "gt":       cached judge outputs for the ground truth (data/cache/judge_gt/<id>.json) or None,
      "agent":    agent voice {id, text, wav16 (numpy), ...} from configs/agent_voice.yaml,
      "pred_is_gt": True for the ceiling run,
      "device":   "cuda" / "cpu",
    }

Outputs in --out: metrics.csv (one row per utterance), summary.md (mean ± std, per-style and
per-speaker breakdowns), errors.log. Per-utterance json files make the run resumable: a judge is
only recomputed when it is missing from the file or --overwrite is given.
"""
import argparse
import csv
import importlib
import math
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from bhaavsetu.eval.common import (
    SR,
    is_scalar,
    load_agent_voice,
    load_json,
    load_wav16,
    read_manifest,
    save_json,
)

DEFAULT_JUDGES = ["wer", "utmos", "sim", "emotion", "prosody"]
META_COLUMNS = ["id", "speaker", "style", "emotion_coarse", "dur", "pred_dur"]
# Headline metrics, in display order; anything else numeric is appended alphabetically.
HEADLINE = [
    "wer", "utmos", "sim_agent", "sim_user", "emo_correct", "emo_conf",
    "f0_r", "f0_rmse_st", "energy_r", "f0_mean_hz", "f0_std_st", "voiced_ratio", "speaking_rate_wps",
]
NON_NUMERIC_HINT = {"emo_pred", "text_asr"}  # strings: kept in csv, excluded from means


# ---------------------------------------------------------------- judges

class Judge:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        self.module = importlib.import_module(f"bhaavsetu.eval.{name}")
        if not hasattr(self.module, "score"):
            raise AttributeError(f"bhaavsetu.eval.{name} has no score(pred_wav16, ref)")
        self.loaded = False

    def score(self, pred_wav16, ref):
        if not self.loaded:
            if hasattr(self.module, "load"):
                t0 = time.time()
                self.module.load(self.device)
                print(f"[{self.name}] loaded in {time.time() - t0:.1f}s", flush=True)
            self.loaded = True
        out = self.module.score(pred_wav16, ref)
        if not isinstance(out, dict):
            raise TypeError(f"{self.name}.score returned {type(out).__name__}, expected dict")
        return out


# ---------------------------------------------------------------- per-utterance loop

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def default_out_dir(pred, manifests):
    tag = "gt" if pred == "gt" else Path(pred).name
    stems = "+".join(Path(m).stem for m in manifests)
    return Path("runs") / "eval" / tag / stems


def pred_wav_path(pred, row):
    return Path(row["wav16"]) if pred == "gt" else Path(pred) / f"{row['id']}.wav"


def score_utterance(row, judges, args, agent, record, log):
    """Runs the judges missing from `record` (resume) and returns the updated record."""
    meta = record.setdefault("_meta", {"id": row["id"], "judges": [], "errors": {}, "elapsed": {}})
    todo = [j for j in judges if j.name not in meta["judges"]]
    if not todo:
        return record, "cached"

    pred_path = pred_wav_path(args.pred, row)
    pred_path = Path("/group-volume/g.gaurav0/expresso/") / pred_path
    if not pred_path.exists():
        meta["errors"]["_pred"] = f"missing {pred_path}"
        log.write(f"{row['id']}\t_pred\tmissing {pred_path}\n")
        return record, "missing"

    pred = load_wav16(pred_path)
    pred_is_gt = args.pred == "gt"
    ref = {
        "row": row,
        "gt_wav16": pred if pred_is_gt else load_wav16(row["wav16"]),
        "gt": None if pred_is_gt else load_json(Path(args.gt_cache) / f"{row['id']}.json"),
        "agent": agent,
        "pred_is_gt": pred_is_gt,
        "device": args.device,
    }
    meta["pred"] = str(pred_path)
    record["pred_dur"] = round(len(pred) / SR, 3)

    for judge in todo:
        t0 = time.time()
        try:
            out = judge.score(pred, ref)
        except NotImplementedError:
            raise
        except Exception as e:
            meta["errors"][judge.name] = repr(e)
            log.write(f"{row['id']}\t{judge.name}\t{e!r}\n{traceback.format_exc()}\n")
            log.flush()
            continue
        record.update(out)
        meta["errors"].pop(judge.name, None)
        meta["judges"].append(judge.name)
        meta["elapsed"][judge.name] = round(time.time() - t0, 3)
    meta["updated"] = datetime.now().isoformat(timespec="seconds")
    return record, "computed"


def run(args):
    rows = []
    for m in args.manifest:
        rows += read_manifest(m)
    if args.limit is not None:
        rows = rows[: args.limit]

    out_dir = Path(args.out) if args.out else default_out_dir(args.pred, args.manifest)
    if args.judge_cache:
        cache_dir = Path(args.judge_cache)
    else:
        cache_dir = Path("data/cache/judge_gt") if args.pred == "gt" else out_dir / "per_utt"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    judges = [Judge(name, args.device) for name in args.judges]
    agent = load_agent_voice(args.agent_voice)
    print(f"pred={args.pred} rows={len(rows)} judges={args.judges} out={out_dir} cache={cache_dir} "
          f"agent={agent['id']}", flush=True)

    csv_rows, n_errors, status, t0 = [], Counter(), Counter(), time.time()
    with open(out_dir / "errors.log", "a", encoding="utf-8") as log:
        log.write(f"# {datetime.now().isoformat(timespec='seconds')} pred={args.pred}\n")
        for i, row in enumerate(rows, 1):
            cache_path = cache_dir / f"{row['id']}.json"
            record = {} if args.overwrite else (load_json(cache_path) or {})
            before = set(record.get("_meta", {}).get("judges", []))
            record, how = score_utterance(row, judges, args, agent, record, log)
            status[how] += 1
            after = set(record.get("_meta", {}).get("judges", []))
            if after != before or not cache_path.exists():
                save_json(cache_path, record)
            for name, msg in record.get("_meta", {}).get("errors", {}).items():
                n_errors[name] += 1
            csv_rows.append(flatten(row, record))
            if i % 50 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} computed={status['computed']} cached={status['cached']} "
                      f"missing={status['missing']} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    columns = ordered_columns(csv_rows)
    write_csv(out_dir / "metrics.csv", csv_rows, columns)
    text = summarize(csv_rows, columns, args, rows, n_errors, out_dir)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out_dir / 'metrics.csv'} and {out_dir / 'summary.md'}")


# ---------------------------------------------------------------- metrics.csv

def flatten(row, record):
    out = {k: row.get(k) for k in META_COLUMNS if k != "pred_dur"}
    out["pred_dur"] = record.get("pred_dur")
    for k, v in record.items():
        if k.startswith("_") or k == "pred_dur":
            continue
        if is_scalar(v):
            out[k] = v
    out["error"] = ";".join(f"{k}:{v}" for k, v in record.get("_meta", {}).get("errors", {}).items())
    return out


def ordered_columns(csv_rows):
    seen = set(META_COLUMNS) | {"error"}
    extra = sorted({k for r in csv_rows for k in r} - seen)
    head = [k for k in HEADLINE if k in extra]
    rest = [k for k in extra if k not in head]
    return META_COLUMNS + head + rest + ["error"]


def write_csv(path, csv_rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: fmt_cell(r.get(k)) for k in columns})


def fmt_cell(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else f"{v:.6g}"
    return v


# ---------------------------------------------------------------- summary.md

def numeric_columns(csv_rows, columns):
    cols = []
    for c in columns:
        if c in META_COLUMNS or c in ("error",) or c in NON_NUMERIC_HINT:
            continue
        vals = [r.get(c) for r in csv_rows if r.get(c) is not None]
        if vals and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in vals):
            cols.append(c)
    return cols


def col_values(csv_rows, c):
    return np.array([float(r[c]) if r.get(c) is not None else np.nan for r in csv_rows], dtype=np.float64)


def mean_std_table(csv_rows, cols):
    lines = ["| metric | mean | std | n |", "|---|---:|---:|---:|"]
    for c in cols:
        v = col_values(csv_rows, c)
        n = int(np.isfinite(v).sum())
        if n == 0:
            lines.append(f"| {c} | – | – | 0 |")
        else:
            lines.append(f"| {c} | {np.nanmean(v):.4g} | {np.nanstd(v):.3g} | {n} |")
    return "\n".join(lines)


def group_table(csv_rows, cols, key):
    groups = defaultdict(list)
    for r in csv_rows:
        groups[r.get(key)].append(r)
    lines = [f"| {key} | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for g in sorted(groups, key=str):
        cells = []
        for c in cols:
            v = col_values(groups[g], c)
            cells.append(f"{np.nanmean(v):.3g}" if np.isfinite(v).any() else "–")
        lines.append(f"| {g} | {len(groups[g])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def crosstab(csv_rows, row_key, col_key):
    counts = defaultdict(Counter)
    for r in csv_rows:
        if r.get(col_key) is not None:
            counts[r.get(row_key)][r.get(col_key)] += 1
    labels = sorted({c for row in counts.values() for c in row}, key=str)
    lines = [f"| {row_key} \\ {col_key} | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for g in sorted(counts, key=str):
        lines.append(f"| {g} | " + " | ".join(str(counts[g][l]) for l in labels) + " |")
    return "\n".join(lines)


def summarize(csv_rows, columns, args, rows, n_errors, out_dir):
    num = numeric_columns(csv_rows, columns)
    headline = [c for c in HEADLINE if c in num] or num[:8]
    title = "ground truth" if args.pred == "gt" else args.pred
    parts = [
        f"# Eval summary: {title}",
        "",
        f"- manifest: {', '.join(args.manifest)}",
        f"- utterances: {len(rows)}; with errors: {sum(1 for r in csv_rows if r['error'])}",
        f"- judges: {', '.join(args.judges)}",
        f"- agent voice: {args.agent_voice}",
        f"- commit: {git_commit()}; date: {datetime.now().isoformat(timespec='minutes')}",
        f"- files: {out_dir / 'metrics.csv'}",
        "",
        "## Overall (mean ± std over utterances)",
        "",
        mean_std_table(csv_rows, num) if num else "_no numeric metrics_",
    ]
    if headline:
        parts += ["", "## Per style", "", group_table(csv_rows, headline, "style"),
                  "", "## Per speaker", "", group_table(csv_rows, headline, "speaker")]
    if any(r.get("emo_pred") is not None for r in csv_rows):
        parts += ["", "## Emotion judge: style × predicted class (counts)", "", crosstab(csv_rows, "style", "emo_pred"),
                  "", "## Emotion judge: emotion_coarse × predicted class (counts)", "",
                  crosstab(csv_rows, "emotion_coarse", "emo_pred")]
    if n_errors:
        parts += ["", "## Errors", ""] + [f"- {k}: {v} utterances (see errors.log)" for k, v in sorted(n_errors.items())]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- cli

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", nargs="+", required=True, help="Manifest .jsonl file(s)")
    p.add_argument("--pred", required=True, help="Directory of <id>.wav predictions, or 'gt' for ground-truth audio")
    p.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES, help=f"Judge modules (default: {' '.join(DEFAULT_JUDGES)})")
    p.add_argument("--agent-voice", default="configs/agent_voice.yaml")
    p.add_argument("--out", default=None, help="Output dir (default runs/eval/<pred>/<manifest>)")
    p.add_argument("--judge-cache", default=None,
                   help="Per-utterance json dir (default data/cache/judge_gt for --pred gt, else <out>/per_utt)")
    p.add_argument("--gt-cache", default="data/cache/judge_gt", help="Where to read cached ground-truth judge outputs")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true", help="Recompute all judges even if cached")
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = p.parse_args(argv)
    if args.device is None:
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    return args


def main(argv=None):
    args = parse_args(argv)
    print(args)
    run(args)


if __name__ == "__main__":
    main()
