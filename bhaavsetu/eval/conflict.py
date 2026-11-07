"""RQ2 / RQ3-LLM: lexical/acoustic conflict-set evaluation of reply *content*.

Phases (each writes to runs/conflict/):
    python -m bhaavsetu.eval.conflict generate --bridges runs/stage2/gpsi_*/gpsi.pt [--ultravox]
    python -m bhaavsetu.eval.conflict generate --append      # only bridges trained since (cached rest)
    python -m bhaavsetu.eval.conflict judge
    python -m bhaavsetu.eval.conflict report

Items
  A "cremad"   test speakers (unseen) x held-out sentences (TIE, IWW, ITH) x every emotion/intensity:
               real audio, same words, different delivery.
  B "heldout"  20 held-out everyday texts x 6 emotions, each paired with z of a random test-speaker
               clip of that emotion (synthetic dialogue; texts never seen by g_psi).

Systems
  text_only     frozen LLM, transcript only (rate 0)
  tag_pred      "[The user sounds X.]" with X = argmax p(e|z) from the q_phi emotion head (~2.6 bits)
  tag_oracle    same with the true label (= the privileged teacher, an upper bound)
  bhaavsetu@R   frozen LLM + g_psi(mu) soft prompts, one per trained capacity
  ultravox      Ultravox v0.6 end-to-end on the raw audio (set A only)

Judge (Qwen2.5-7B-Instruct, a different model family) per (text, reply):
  recoverability  guess the user's emotion from the reply alone (6-way accuracy vs truth)
  appropriateness 1-5 given the true delivery
Plus: distinct-reply rate across emotions for the same (speaker, sentence) group.
"""
import argparse
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from bhaavsetu.data.cremad import EMOTIONS, CremadSplit
from bhaavsetu.llm.prompts import (CREMAD_HELDOUT_SENTS, EMOTION_CUE, SYSTEM_PROMPT, TEACHER_SYSTEM,
                                   strip_stage_directions, tag_text, text_pool)

OUT = Path("runs/conflict")
JUDGE_DIR = "Qwen/Qwen2.5-7B-Instruct"
JUDGE_LABELS = {"angry": "angry", "disgusted": "disgust", "fearful": "fear", "happy": "happy",
                "neutral": "neutral", "sad": "sad"}


def build_items(seed=0):
    rows = [json.loads(line) for line in open("data/manifests/cremad_test.jsonl")]
    items = [{"set": "cremad", "id": r["id"], "text": r["text"], "emotion": r["emotion"],
              "speaker": r["speaker"], "group": f"{r['speaker']}_{r['sentence']}", "wav16": r["wav16"],
              "clip": r["id"]}
             for r in rows if r["sentence"] in CREMAD_HELDOUT_SENTS]
    rng = random.Random(seed)
    by_emo = defaultdict(list)
    for r in rows:
        by_emo[r["emotion"]].append(r)
    for tid, text in text_pool("heldout"):
        if tid.startswith("cremad_"):
            continue
        for e in EMOTIONS:
            r = rng.choice(by_emo[e])
            items.append({"set": "heldout", "id": f"{tid}_{e}", "text": text, "emotion": e,
                          "speaker": r["speaker"], "group": tid, "wav16": r["wav16"], "clip": r["id"]})
    return items


@torch.no_grad()
def test_posteriors(vae_path):
    from bhaavsetu.train.stage1_vae import load_vae

    vae, ck = load_vae(vae_path)
    data = CremadSplit("test", norm=ck["norm"])
    mus = []
    for i in range(0, data.n, 256):
        b = data.batch(range(i, min(i + 256, data.n)))
        mus.append(vae.enc(b["h"], b["mask"])[0])
    mu = torch.cat(mus)
    pred = vae.emo_head(mu).argmax(-1).cpu().numpy()
    out = {cid: (mu[k].cpu(), EMOTIONS[pred[k]]) for k, cid in enumerate(data.ids)}
    del data
    torch.cuda.empty_cache()
    return out, ck["config"]["lam_emo"] > 0


def _batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i: i + n]


def generate(args):
    from bhaavsetu.llm.model import chat_prompt, generate_batch, load_llama
    from bhaavsetu.models.soft_prompt import generate_with_z
    from bhaavsetu.train.stage2_softprompt import load_bridge

    OUT.mkdir(parents=True, exist_ok=True)
    if args.append:  # keep the items and every system already generated; only add new bridges
        items = json.loads((OUT / "items.json").read_text())
        replies = json.loads((OUT / "replies.json").read_text())
    else:
        items = build_items()
        (OUT / "items.json").write_text(json.dumps(items, indent=1))
        replies = {}
    tok, llm = load_llama()

    def run_text(name, system, user_fn):
        out = {}
        for chunk in _batched(items, args.bs):
            prompts = [chat_prompt(tok, system, user_fn(it)) for it in chunk]
            for it, r in zip(chunk, generate_batch(tok, llm, prompts)):
                out[it["id"]] = strip_stage_directions(r)
        replies[name] = out
        print("done", name, flush=True)

    if not args.append:
        run_text("text_only", SYSTEM_PROMPT, lambda it: it["text"])
        run_text("tag_oracle", TEACHER_SYSTEM, lambda it: tag_text(it["text"], it["emotion"]))
        post, has_head = test_posteriors(args.tag_vae)
        assert has_head, "--tag-vae must be a VIB checkpoint (trained emotion head)"
        run_text("tag_pred", TEACHER_SYSTEM, lambda it: tag_text(it["text"], post[it["clip"]][1]))
        replies["_tag_pred_labels"] = {it["id"]: post[it["clip"]][1] for it in items}

    for path in sorted(sum([glob.glob(p) for p in args.bridges], [])):
        name = "bhaavsetu@" + Path(path).parent.name
        if name in replies:
            continue
        bridge, bck = load_bridge(path)
        post, _ = test_posteriors(bck["vae"])
        out = {}
        for chunk in _batched(items, args.bs):
            z = torch.stack([post[it["clip"]][0] for it in chunk])
            for it, r in zip(chunk, generate_with_z(tok, llm, bridge, [it["text"] for it in chunk], z)):
                out[it["id"]] = strip_stage_directions(r)
        replies[name] = out
        print("done", name, flush=True)
    (OUT / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))

    if args.ultravox and "ultravox" not in replies:
        del llm
        torch.cuda.empty_cache()
        replies["ultravox"] = run_ultravox([it for it in items if it["set"] == "cremad"])
        (OUT / "replies.json").write_text(json.dumps(replies, indent=1, ensure_ascii=False))


def run_ultravox(items):
    import soundfile as sf
    import transformers

    from bhaavsetu.llm.model import _ROOT

    pipe = transformers.pipeline("ultravox-pipeline", model=str(_ROOT / "ultravox-v0_6-llama-3_1-8b"),
                                 trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0})
    tok = pipe.tokenizer
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
    out = {}
    for k, it in enumerate(items):
        wav, _ = sf.read(it["wav16"], dtype="float32")
        inp = pipe.preprocess({"turns": [{"role": "system", "content": SYSTEM_PROMPT}], "audio": wav,
                               "sampling_rate": 16000})
        inp = {kk: (v.to(pipe.device) if torch.is_tensor(v) else v) for kk, v in inp.items()}
        with torch.no_grad():
            gen = pipe.model.generate(**inp, max_new_tokens=80, do_sample=False, eos_token_id=eos)
        n_in = inp["input_ids"].shape[1]
        out[it["id"]] = strip_stage_directions(tok.decode(gen[0][n_in:], skip_special_tokens=True))
        if k % 50 == 0:
            print("ultravox", k, out[it["id"]][:80], flush=True)
    return out


# --------------------------------------------------------------------------- judge
RECOV_PROMPT = (
    'A user said to a voice assistant: "{text}"\nThe assistant replied: "{reply}"\n\n'
    "The user's words are ambiguous; only their tone of voice tells how they felt. Judging ONLY from "
    "how the assistant's reply reacts, how did the user most likely sound? Answer with exactly one "
    "word from: angry, disgusted, fearful, happy, neutral, sad."
)
APPROP_PROMPT = (
    'A user said to a voice assistant: "{text}", and they sounded {cue}.\n'
    'The assistant replied: "{reply}"\n\n'
    "Rate from 1 to 5 how appropriate the reply is to BOTH the user's words and their emotional "
    "state (1 = ignores or contradicts how they feel, 5 = natural, emotionally fitting and helpful). "
    "Answer with a single digit."
)


def judge(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = {it["id"]: it for it in json.loads((OUT / "items.json").read_text())}
    replies = json.loads((OUT / "replies.json").read_text())
    tok = AutoTokenizer.from_pretrained(JUDGE_DIR)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(JUDGE_DIR, torch_dtype=torch.bfloat16).cuda().eval()
    path = OUT / "judgements.json"
    scores = json.loads(path.read_text()) if path.exists() else {}

    def ask(prompts):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=4, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower() for o in out]

    for system, reps in replies.items():
        if system.startswith("_") or system in scores:
            continue
        ids = [i for i in reps if i in items]
        res = {}
        for chunk in _batched(ids, args.bs):
            rec = ask([RECOV_PROMPT.format(text=items[i]["text"], reply=reps[i]) for i in chunk])
            app = ask([APPROP_PROMPT.format(text=items[i]["text"], cue=EMOTION_CUE[items[i]["emotion"]],
                                            reply=reps[i]) for i in chunk])
            for i, r, a in zip(chunk, rec, app):
                word = re.findall(r"[a-z]+", r)
                digit = re.findall(r"[1-5]", a)
                res[i] = {"recov": JUDGE_LABELS.get(word[0], "other") if word else "other",
                          "approp": int(digit[0]) if digit else None}
        scores[system] = res
        path.write_text(json.dumps(scores, indent=1))
        print("judged", system, flush=True)


# --------------------------------------------------------------------------- report
def report(args):
    items = {it["id"]: it for it in json.loads((OUT / "items.json").read_text())}
    replies = json.loads((OUT / "replies.json").read_text())
    scores = json.loads((OUT / "judgements.json").read_text())
    order = ["text_only", "tag_pred", "tag_oracle", "ultravox"]
    systems = [s for s in order if s in scores] + sorted(s for s in scores if s.startswith("bhaavsetu@"))
    lines = ["| system | set | n | recoverability ↑ | appropriateness ↑ | approp. (neutral items) | distinct replies across emotions ↑ |",
             "|---|---|---:|---:|---:|---:|---:|"]
    table = []
    for s in systems:
        for subset in ("cremad", "heldout", "all"):
            ids = [i for i in scores[s] if subset == "all" or items[i]["set"] == subset]
            if not ids:
                continue
            rec = np.mean([scores[s][i]["recov"] == items[i]["emotion"] for i in ids])
            app = np.mean([scores[s][i]["approp"] or 1 for i in ids])
            neu = [scores[s][i]["approp"] or 1 for i in ids if items[i]["emotion"] == "neutral"]
            groups = defaultdict(list)
            for i in ids:
                groups[items[i]["group"]].append(replies[s][i])
            distinct = np.mean([len(set(g)) / len(g) for g in groups.values() if len(g) > 1])
            row = {"system": s, "set": subset, "n": len(ids), "recov": rec, "approp": app,
                   "approp_neutral": float(np.mean(neu)) if neu else float("nan"), "distinct": distinct}
            table.append(row)
            lines.append(f"| {s} | {subset} | {len(ids)} | {rec:.3f} | {app:.2f} | {row['approp_neutral']:.2f} | {distinct:.2f} |")
    if "_tag_pred_labels" in replies:
        lab = replies["_tag_pred_labels"]
        acc = np.mean([lab[i] == items[i]["emotion"] for i in lab if items[i]["set"] == "cremad"])
        lines.append(f"\nEmotion-head accuracy behind tag_pred (set A): {acc:.3f}")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    (OUT / "table.json").write_text(json.dumps(table, indent=1))
    print("\n".join(lines))
    examples(items, replies)


def examples(items, replies, n_groups=3):
    """Same words, different delivery: qualitative pairs for the report."""
    systems = [s for s in ("text_only", "ultravox") if s in replies] + sorted(
        s for s in replies if s.startswith("bhaavsetu@"))[-1:]
    groups = defaultdict(list)
    for i, it in items.items():
        if it["set"] == "cremad" and it["id"].endswith("_XX") or it["set"] == "heldout":
            groups[it["group"]].append(i)
    md = ["# Same words, different delivery\n"]
    for g in list(groups)[:: max(1, len(groups) // n_groups)][:n_groups * 2]:
        ids = sorted(groups[g], key=lambda i: EMOTIONS.index(items[i]["emotion"]))
        md.append(f"## \"{items[ids[0]]['text']}\"\n")
        md.append("| delivery | " + " | ".join(systems) + " |")
        md.append("|---|" + "---|" * len(systems))
        for i in ids:
            cells = [replies[s].get(i, "—").replace("|", "/") for s in systems]
            md.append(f"| {items[i]['emotion']} | " + " | ".join(cells) + " |")
        md.append("")
    (OUT / "examples.md").write_text("\n".join(md))
    print("wrote", OUT / "examples.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["generate", "judge", "report"])
    ap.add_argument("--bridges", nargs="*", default=["runs/stage2/*/gpsi.pt"])
    ap.add_argument("--tag-vae", default="runs/vae/vib_C8/ckpt.pt")
    ap.add_argument("--ultravox", action="store_true")
    ap.add_argument("--append", action="store_true", help="generate only bridges missing from replies.json")
    ap.add_argument("--bs", type=int, default=48)
    args = ap.parse_args()
    {"generate": generate, "judge": judge, "report": report}[args.phase](args)


if __name__ == "__main__":
    main()
