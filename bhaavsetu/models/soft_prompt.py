"""g_psi: inject the paralinguistic latent z into a frozen LLM as k soft-prompt vectors.

The user message becomes  "[Delivery cues: <ph> x k ] <transcript>"  where <ph> is a reserved
Llama-3 special token. After embedding the token ids, the k placeholder positions are overwritten
with  P0 + MLP(z):
  - P0 (k x d_model) is initialised from the embeddings of a short descriptive phrase and is
    trainable, so the prompt starts as ordinary text;
  - the MLP's last layer is zero-initialised, so at step 0 the output does not depend on z and the
    frozen LLM behaves exactly as with the anchor phrase (tested in tests/test_soft_prompt.py).

Learning objective (proposal block 3): next-token cross-entropy l_content on the target reply,
with z ~ q_phi(z | h) sampled from the frozen encoder.
"""
import torch
import torch.nn as nn

from bhaavsetu.llm.prompts import SOFT_PROMPT_MARKER, SYSTEM_PROMPT

PLACEHOLDER = "<|reserved_special_token_10|>"
ANCHOR_PHRASE = " the speaker's tone of voice sounds like this"


class SoftPromptBridge(nn.Module):
    def __init__(self, d_z, d_model, k=8, hid=512, anchor=None):
        super().__init__()
        self.k, self.d_model = k, d_model
        self.mlp = nn.Sequential(nn.Linear(d_z, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, k * d_model))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.anchor = nn.Parameter(anchor.clone().float() if anchor is not None else torch.zeros(k, d_model))

    def forward(self, z):
        return self.anchor.unsqueeze(0) + self.mlp(z.float()).view(-1, self.k, self.d_model)


def anchor_from_embeddings(tok, embed, k=8):
    ids = tok(ANCHOR_PHRASE, add_special_tokens=False)["input_ids"]
    ids = (ids * k)[:k]
    with torch.no_grad():
        return embed(torch.tensor(ids, device=embed.weight.device)).float().cpu()


def user_content(text, k=8):
    return f"{SOFT_PROMPT_MARKER}{PLACEHOLDER * k}] {text}"


def build_prompt(tok, text, k=8, system=SYSTEM_PROMPT, history=None):
    msgs = [{"role": "system", "content": system}] + list(history or [])
    msgs.append({"role": "user", "content": user_content(text, k)})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def splice(tok, embed, input_ids, soft):
    """Embed input_ids and overwrite each row's k placeholder positions with soft[b]."""
    ph = tok.convert_tokens_to_ids(PLACEHOLDER)
    emb = embed(input_ids)
    pos = input_ids == ph
    assert int(pos.sum()) == soft.shape[0] * soft.shape[1], "placeholder count mismatch"
    emb = emb.clone()
    emb[pos] = soft.to(emb.dtype).reshape(-1, soft.shape[-1])
    return emb


@torch.no_grad()
def generate_with_z(tok, model, bridge, texts, z, max_new_tokens=80, embed=None, history=None):
    """Greedy batched generation from (transcript, z) pairs. `model` is any Llama CausalLM."""
    embed = embed or model.get_input_embeddings()
    prompts = [build_prompt(tok, t, bridge.k, history=history) for t in texts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    soft = bridge(z.to(model.device))
    emb = splice(tok, embed, enc["input_ids"], soft)
    out = model.generate(inputs_embeds=emb, attention_mask=enc["attention_mask"],
                         max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         pad_token_id=tok.pad_token_id,
                         eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")])
    return [" ".join(tok.decode(o, skip_special_tokens=True).split()) for o in out]
