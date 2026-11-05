"""Stage 2: train g_psi so that the frozen LLM, given (transcript, z), replies like the teacher.

    python -m bhaavsetu.train.stage2_softprompt --vae runs/vae/vib_C8/ckpt.pt --name gpsi_vib_C8

Each step: sample teacher items (text, emotion, reply); for each, draw a *real* CREMA-D train
clip with that emotion (different speakers every time) and sample z ~ q_phi(z | h) from the
frozen encoder. Loss = next-token CE on the reply tokens only (l_content).

--contrast N adds an InfoNCE term over deliveries (the training analogue of the Î metric in
bhaavsetu/eval/llm_ce.py): the same reply y_e is also scored under z of N other emotions and
    l_nce = -log softmax_j( log p(y_e | t, z_j) )[matched],  j in {e, e'_1..e'_N}
is added with weight --lam-con. Pure CE lets g_psi lower the loss by moving every z toward the
teacher's average style; l_nce only rewards what tells the deliveries apart.
Writes runs/stage2/<name>/{gpsi.pt, log.csv}.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bhaavsetu.data.cremad import EMOTIONS
from bhaavsetu.data.posteriors import all_posteriors
from bhaavsetu.llm.model import load_llama
from bhaavsetu.models.soft_prompt import SoftPromptBridge, anchor_from_embeddings, build_prompt, splice


def posterior_bank(vae_path, split="train"):
    """mu, logvar of every clip in a split, grouped by emotion (on CPU; from the posterior cache)."""
    post = all_posteriors(vae_path)
    ck = torch.load(vae_path, map_location="cpu", weights_only=False)
    keep = torch.tensor([sp == split for sp in post["split"]])
    emo = np.array(post["emotion"])[keep.numpy()]
    mu, lv = post["mu"][keep], post["logvar"][keep]
    bank = {e: (mu[torch.from_numpy(emo == e)], lv[torch.from_numpy(emo == e)]) for e in EMOTIONS}
    torch.cuda.empty_cache()
    return bank, ck


def tokenize_example(tok, text, reply, k):
    prompt = build_prompt(tok, text, k)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(reply + "<|eot_id|>", add_special_tokens=False)["input_ids"]
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def collate(tok, examples, k):
    seqs = [tokenize_example(tok, e["text"], e["reply"], k) for e in examples]
    L = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id)
    labels = torch.full((len(seqs), L), -100)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, lab) in enumerate(seqs):  # right padding for training
        ids[i, : len(s)] = torch.tensor(s)
        labels[i, : len(s)] = torch.tensor(lab)
        att[i, : len(s)] = 1
    return ids, labels, att


def sample_z(bank, emotions, stochastic=True):
    zs = []
    for e in emotions:
        mu, lv = bank[e]
        j = random.randrange(len(mu))
        z = mu[j] + (0.5 * lv[j]).exp() * torch.randn_like(mu[j]) if stochastic else mu[j]
        zs.append(z)
    return torch.stack(zs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--teacher", default="data/stage2/teacher_train.jsonl")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contrast", type=int, default=0, help="negative deliveries per example (0 = CE only)")
    ap.add_argument("--lam-con", type=float, default=0.1)
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path("runs/stage2") / args.name
    out.mkdir(parents=True, exist_ok=True)

    bank, vae_ck = posterior_bank(args.vae)
    items = [json.loads(line) for line in open(args.teacher, encoding="utf-8")]
    tok, llm = load_llama()
    tok.padding_side = "right"
    embed = llm.get_input_embeddings()
    llm.gradient_checkpointing_enable()
    llm.config.use_cache = False
    llm.enable_input_require_grads()

    bridge = SoftPromptBridge(vae_ck["config"]["d"], embed.weight.shape[1], k=args.k,
                              anchor=anchor_from_embeddings(tok, embed, args.k)).cuda()
    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "ce", "secs"] + (["nce"] if args.contrast else []))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = random.sample(items, args.bs)
        ids, labels, att = collate(tok, batch, args.k)
        ids, labels, att = ids.cuda(), labels.cuda(), att.cuda()
        emos = [e["emotion"] for e in batch]
        z = sample_z(bank, emos).cuda()
        if args.contrast:  # rows: [matched | negative 1 | ... | negative N], each block = the batch
            negs = [random.sample([x for x in EMOTIONS if x != e], args.contrast) for e in emos]
            z = torch.cat([z] + [sample_z(bank, [n[j] for n in negs]).cuda() for j in range(args.contrast)])
            ids, labels, att = ids.repeat(1 + args.contrast, 1), labels.repeat(1 + args.contrast, 1), \
                att.repeat(1 + args.contrast, 1)
        emb = splice(tok, embed, ids, bridge(z))
        logits = llm(inputs_embeds=emb, attention_mask=att).logits
        B = len(batch)
        tgt = labels[:, 1:]
        mask = tgt != -100
        tok_lp = -F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                  ignore_index=-100, reduction="none").view(tgt.shape)  # 0 where masked
        ce = -tok_lp[:B].sum() / mask[:B].sum()
        loss, nce = ce, None
        if args.contrast:
            seq = tok_lp.sum(1).view(1 + args.contrast, B).t()  # [B, 1+N] log p(y_e | t, z_j)
            nce = -torch.log_softmax(seq, 1)[:, 0].mean()
            loss = ce + args.lam_con * nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0 or step == 1:
            extra = [f"{nce.item():.4f}"] if nce is not None else []
            log.writerow([step, f"{ce.item():.4f}", f"{time.time() - t0:.0f}"] + extra)
            log_f.flush()
            print(f"step {step} ce {ce.item():.4f}" + (f" nce {nce.item():.4f}" if nce is not None else "")
                  + f" {time.time() - t0:.0f}s", flush=True)
    log_f.close()
    torch.save({"state": bridge.state_dict(), "k": args.k, "d_z": vae_ck["config"]["d"],
                "d_model": embed.weight.shape[1], "vae": args.vae, "config": vars(args)}, out / "gpsi.pt")
    print("saved", out / "gpsi.pt")


def load_bridge(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    b = SoftPromptBridge(ck["d_z"], ck["d_model"], k=ck["k"]).to(device)
    b.load_state_dict(ck["state"])
    return b.eval(), ck


if __name__ == "__main__":
    main()
