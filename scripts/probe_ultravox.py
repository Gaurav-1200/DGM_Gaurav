"""RQ2 ("present != used"), part 1: is emotion linearly decodable from Ultravox's audio embeddings?

    python scripts/probe_ultravox.py

For every CREMA-D clip we run Ultravox v0.6's own audio tower (fine-tuned Whisper-turbo encoder)
and multimodal projector -- exactly the soft tokens that Llama-3.1-8B receives -- and mean-pool:
    whisper : audio tower last hidden state (1280-d)
    proj    : projector output in the LLM embedding space (4096-d)
A logistic-regression emotion probe is fit on train speakers and scored on unseen test speakers.
High accuracy here + affect-blind replies in the conflict set = information present but not used.
Writes runs/probe/ultravox.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.eval.common import read_manifest  # noqa: E402
from bhaavsetu.eval.rd_curve import probe  # noqa: E402
from bhaavsetu.llm.model import _ROOT  # noqa: E402


@torch.no_grad()
def embed_all(pipe, rows):
    feats = {"whisper": [], "proj": []}
    m = pipe.model
    for k, r in enumerate(rows):
        wav, _ = sf.read(r["wav16"], dtype="float32")
        inp = pipe.preprocess({"turns": [], "audio": wav, "sampling_rate": 16000})
        av = inp["audio_values"].to(m.device, m.audio_tower.dtype)
        hid = m.audio_tower.forward(av, audio_len=inp["audio_lens"].to(m.device)).last_hidden_state
        n_tok = int(inp["audio_token_len"][0])
        proj = m.multi_modal_projector.forward(hid.to(torch.bfloat16))[0, :n_tok]
        n_frames = min(hid.shape[1], n_tok * m.config.stack_factor)
        feats["whisper"].append(hid[0, :n_frames].float().mean(0).cpu().numpy())
        feats["proj"].append(proj.float().mean(0).cpu().numpy())
        if k % 1000 == 0:
            print(k, len(rows), flush=True)
    return {kk: np.stack(v) for kk, v in feats.items()}


def main():
    pipe = transformers.pipeline("ultravox-pipeline", model=str(_ROOT / "ultravox-v0_6-llama-3_1-8b"),
                                 trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0})
    tr = read_manifest("data/manifests/cremad_train.jsonl")
    te = read_manifest("data/manifests/cremad_test.jsonl")
    f_tr, f_te = embed_all(pipe, tr), embed_all(pipe, te)
    y_tr = np.array([r["emotion"] for r in tr])
    y_te = np.array([r["emotion"] for r in te])
    res = {}
    for name in f_tr:
        acc, f1, _ = probe(f_tr[name], y_tr, f_te[name], y_te)
        res[name] = {"emo_acc": acc, "emo_f1": f1, "dim": int(f_tr[name].shape[1])}
        print(name, res[name], flush=True)
    out = Path("runs/probe")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ultravox.json").write_text(json.dumps(res, indent=1))
    np.savez(out / "ultravox_feats.npz", **{f"{k}_train": v for k, v in f_tr.items()},
             **{f"{k}_test": v for k, v in f_te.items()})


if __name__ == "__main__":
    main()
