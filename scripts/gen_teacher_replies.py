"""Generate the stage-2 synthetic emotional dialogues with a privileged teacher.

The teacher is the same frozen Llama-3.1-8B-Instruct, but it is *told* the delivery
("[The user sounds angry and irritated.] <text>"). The student (frozen LLM + g_psi(z)) never
sees the label: it must recover the same behaviour from z computed on real audio.

    python scripts/gen_teacher_replies.py                    # train texts x 6 emotions x 3 samples
    python scripts/gen_teacher_replies.py --split heldout --samples 1 --greedy

Writes data/stage2/teacher_<split>.jsonl: {text_id, text, emotion, sample, reply}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bhaavsetu.data.cremad import EMOTIONS  # noqa: E402
from bhaavsetu.llm.model import chat_prompt, generate_batch, load_llama  # noqa: E402
from bhaavsetu.llm.prompts import TEACHER_SYSTEM, strip_stage_directions, tag_text, text_pool  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "heldout"])
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    tok, model = load_llama()
    items = [(tid, text, emo, k) for tid, text in text_pool(args.split) for emo in EMOTIONS
             for k in range(args.samples)]
    out = Path("data/stage2")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"teacher_{args.split}.jsonl"
    t0 = time.time()
    with open(path, "w", encoding="utf-8") as f:
        for i in range(0, len(items), args.bs):
            chunk = items[i: i + args.bs]
            prompts = [chat_prompt(tok, TEACHER_SYSTEM, tag_text(text, emo)) for _, text, emo, _ in chunk]
            replies = generate_batch(tok, model, prompts, temperature=0.0 if args.greedy else 0.8, seed=i)
            for (tid, text, emo, k), rep in zip(chunk, replies):
                f.write(json.dumps({"text_id": tid, "text": text, "emotion": emo, "sample": k,
                                    "reply": strip_stage_directions(rep)}, ensure_ascii=False) + "\n")
            print(f"{i + len(chunk)}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
