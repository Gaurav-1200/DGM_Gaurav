"""RQ3-LLM, judge-free: how many nats about the delivery does the frozen LLM actually take from z?

    python scripts/gen_teacher_replies.py --split heldout --samples 2
    python -m bhaavsetu.eval.llm_ce --bridges runs/stage2/*/gpsi.pt

For held-out texts t (never seen by g_psi) and teacher replies y written for delivery e, we score
y under six conditionings c_e' (e' = each emotion) and compute per reply

    L_e'  = log p_LLM(y | t, c_e')
    I_hat = L_e - log( 1/6 * sum_e' exp L_e' )          (nats, in [0, log 6])
    acc   = [argmax_e' L_e' == e]

For the bridge, c_e' is a *distribution* over z (the test clips of emotion e'), so
L_e' = log mean_k p(y | t, z_k) over K clips (--clips). A single clip per e' (the "/one_clip" row)
is a noisy, downward-biased plug-in: the log-mean-exp over six heavy-tailed sequence likelihoods
is dominated by the luckiest clip. "/prototype" uses the emotion's mean train posterior (bridge
capacity without encoder noise); nll_gain_vs_anchor compares with g_psi's text-only init state.

I_hat is the standard variational lower bound on I(y; e | t) with the LLM as the likelihood
model: the number of nats of the delivery that the conditioned LLM's reply distribution reflects.
Conditionings:
    bhaavsetu@C  c_e' = g_psi(mu_phi(h)) for a test-speaker clip (unseen speaker) of emotion e'
    tag_oracle   c_e' = "[The user sounds e'.]" with the teacher system prompt (upper bound)
    text_only    no conditioning -> I_hat = 0 by construction (reported for completeness)
Writes runs/llm_ce/summary.json.
"""
import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch

from bhaavsetu.data.cremad import EMOTIONS
from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.llm.model import chat_prompt, load_llama
from bhaavsetu.llm.prompts import TEACHER_SYSTEM, tag_text
from bhaavsetu.models.soft_prompt import build_prompt, splice

OUT = Path("runs/llm_ce")


def reply_ids(tok, reply):
    return tok(reply + "<|eot_id|>", add_special_tokens=False)["input_ids"]


@torch.no_grad()
def seq_logprobs(tok, llm, prompts, replies, soft=None):
    """Sum of reply-token log-probs for each (prompt string, reply) pair; optional soft-prompt splice."""
    seqs = [tok(p, add_special_tokens=False)["input_ids"] + reply_ids(tok, r) for p, r in zip(prompts, replies)]
    n_rep = [len(reply_ids(tok, r)) for r in replies]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id)
    att = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    ids, att = ids.cuda(), att.cuda()
    if soft is not None:
        logits = llm(inputs_embeds=splice(tok, llm.get_input_embeddings(), ids, soft), attention_mask=att).logits
    else:
        logits = llm(input_ids=ids, attention_mask=att).logits
    lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
    out = []
    for i, s in enumerate(seqs):
        n = len(s)
        out.append(float(lp[i, n - 1 - n_rep[i]: n - 1].sum()))
    return out


def summarise(L, items):
    """L: [N, 6] log-likelihoods under each emotion conditioning; items carry the true emotion."""
    y = np.array([EMOTIONS.index(it["emotion"]) for it in items])
    Lm = L[np.arange(len(L)), y]
    mix = np.logaddexp.reduce(L, axis=1) - np.log(L.shape[1])
    i_hat = Lm - mix
    return {"I_hat_nats": float(i_hat.mean()), "I_hat_se": float(i_hat.std() / np.sqrt(len(i_hat))),
            "acc": float((L.argmax(1) == y).mean()), "nll_matched": float(-Lm.mean()), "n": len(items)}


def main():
    from bhaavsetu.train.stage2_softprompt import load_bridge

    ap = argparse.ArgumentParser()
    ap.add_argument("--bridges", nargs="*", default=["runs/stage2/*/gpsi.pt"])
    ap.add_argument("--teacher", default="data/stage2/teacher_heldout.jsonl")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="update runs/llm_ce/summary.json instead of replacing it")
    ap.add_argument("--clips", type=int, default=4, help="test clips per emotion (z marginalised)")
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.teacher, encoding="utf-8")]
    tok, llm = load_llama()
    tok.padding_side = "right"
    res = {}
    if args.merge and (OUT / "summary.json").exists():
        res = json.loads((OUT / "summary.json").read_text())

    if "tag_oracle" not in res:
        L = np.zeros((len(items), len(EMOTIONS)))
        for k, e in enumerate(EMOTIONS):
            for i in range(0, len(items), args.bs):
                ch = items[i: i + args.bs]
                prompts = [chat_prompt(tok, TEACHER_SYSTEM, tag_text(it["text"], e)) for it in ch]
                L[i: i + len(ch), k] = seq_logprobs(tok, llm, prompts, [it["reply"] for it in ch])
        res["tag_oracle"] = summarise(L, items)
        print("tag_oracle", res["tag_oracle"], flush=True)

    for path in sorted(sum([glob.glob(p) for p in args.bridges], [])):
        bridge, bck = load_bridge(path)
        post = all_posteriors(bck["vae"])
        rng = random.Random(args.seed)
        test = {e: [j for j, (sp, em) in enumerate(zip(post["split"], post["emotion"])) if sp == "test" and em == e]
                for e in EMOTIONS}
        name = "bhaavsetu@" + Path(path).parent.name
        C = float(bck["vae"].split("_C")[-1].split("/")[0])
        prompts_all = [build_prompt(tok, it["text"], bridge.k) for it in items]
        replies = [it["reply"] for it in items]

        def score(zs):  # zs: [N, d] -> [N] log-likelihoods
            out = []
            for i in range(0, len(items), args.bs):
                out += seq_logprobs(tok, llm, prompts_all[i: i + args.bs], replies[i: i + args.bs],
                                    soft=bridge(zs[i: i + args.bs].cuda()))
            return np.array(out)

        # K unseen-speaker clips per (item, e'): p(y | t, e') = mean_k p(y | t, z_k)  (z marginalised)
        Lk = np.zeros((len(items), len(EMOTIONS), args.clips))
        for k, e in enumerate(EMOTIONS):
            for c in range(args.clips):
                Lk[:, k, c] = score(post["mu"][[rng.choice(test[e]) for _ in items]])
        res[name] = summarise(np.logaddexp.reduce(Lk, axis=2) - np.log(args.clips), items) | {"C": C}
        res[name + "/one_clip"] = summarise(Lk[:, :, 0], items) | {"C": C}
        # bridge capacity without encoder noise: z = the emotion's prototype (mean train posterior)
        Lp = np.stack([score(post["prototypes"][e].view(1, -1).expand(len(items), -1)) for e in EMOTIONS], 1)
        res[name + "/prototype"] = summarise(Lp, items) | {"C": C}
        # text-only reference through the same prompt: soft = anchor only (g_psi's state at init)
        L0 = []
        for i in range(0, len(items), args.bs):
            n = len(items[i: i + args.bs])
            L0 += seq_logprobs(tok, llm, prompts_all[i: i + args.bs], replies[i: i + args.bs],
                               soft=bridge.anchor.unsqueeze(0).expand(n, -1, -1))
        y = np.array([EMOTIONS.index(it["emotion"]) for it in items])
        Lm = np.logaddexp.reduce(Lk, axis=2)[np.arange(len(items)), y] - np.log(args.clips)
        res[name]["nll_anchor_only"] = float(-np.mean(L0))
        res[name]["nll_gain_vs_anchor"] = float(np.mean(Lm - np.array(L0)))
        for key in (name, name + "/one_clip", name + "/prototype"):
            print(key, res[key], flush=True)

    res["text_only"] = {"I_hat_nats": 0.0, "acc": 1 / len(EMOTIONS), "note": "no conditioning: identical L_e'"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
