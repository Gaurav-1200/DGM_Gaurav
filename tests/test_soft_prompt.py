"""g_psi sanity: zero-initialised bridge is z-independent at step 0; splicing hits only placeholders."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.llm.model import LLAMA_DIR  # noqa: E402
from bhaavsetu.models.soft_prompt import PLACEHOLDER, SoftPromptBridge, build_prompt, splice  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(LLAMA_DIR).exists(), reason="needs the Llama tokenizer")


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained(LLAMA_DIR)
    tok.pad_token = "<|finetune_right_pad_id|>"
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    torch.manual_seed(0)
    return tok, LlamaForCausalLM(cfg).eval()


def test_zero_init_is_z_independent(tiny):
    tok, model = tiny
    bridge = SoftPromptBridge(d_z=16, d_model=64, k=8, anchor=torch.randn(8, 64))
    ids = tok([build_prompt(tok, "Another meeting got added.")] * 2, return_tensors="pt",
              add_special_tokens=False)["input_ids"]
    z = torch.randn(2, 16) * 5
    emb = splice(tok, model.get_input_embeddings(), ids, bridge(z))
    with torch.no_grad():
        logits = model(inputs_embeds=emb).logits
    assert torch.allclose(logits[0], logits[1], atol=1e-5)


def test_splice_only_touches_placeholders(tiny):
    tok, model = tiny
    ids = tok([build_prompt(tok, "Hello there.")], return_tensors="pt", add_special_tokens=False)["input_ids"]
    ph = tok.convert_tokens_to_ids(PLACEHOLDER)
    assert int((ids == ph).sum()) == 8
    embed = model.get_input_embeddings()
    soft = torch.full((1, 8, 64), 7.0)
    with torch.no_grad():
        emb = splice(tok, embed, ids, soft)
        base = embed(ids)
    pos = ids[0] == ph
    assert torch.all(emb[0, pos] == 7.0)
    assert torch.equal(emb[0, ~pos], base[0, ~pos])
