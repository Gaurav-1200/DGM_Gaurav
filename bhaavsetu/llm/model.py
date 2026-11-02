"""Frozen Llama-3.1-8B-Instruct helpers: loading, chat formatting, batched generation.

Ultravox v0.6 wraps exactly these weights (its config points at Meta-Llama-3.1-8B-Instruct and
ships only the audio tower + projector), so anything trained against this model plugs into
`ultravox_pipe.model.language_model` in the live demo unchanged.
"""
import os
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
LLAMA_DIR = os.environ.get("LLAMA_DIR", str(_ROOT / "Meta-Llama-3.1-8B-Instruct"))


def load_llama(device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LLAMA_DIR)
    tok.pad_token = tok.pad_token or "<|finetune_right_pad_id|>"
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(LLAMA_DIR, torch_dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def chat_prompt(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def clean_reply(text):
    return " ".join(text.replace("<|eot_id|>", " ").split()).strip()


@torch.no_grad()
def generate_batch(tok, model, prompts, max_new_tokens=80, temperature=0.0, top_p=0.9, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
              eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")])
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None)
    out = model.generate(**enc, **kw)
    return [clean_reply(tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for o in out]
