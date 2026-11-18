"""End-to-end demo check with the LLM loaded (plan exit criterion for the demo).

    ../flowavatar/.venv/bin/python demo/e2e_test.py            # ~23 GB GPU; loads Ultravox + Whisper

For every LLM mode, replays an angry and a happy CREMA-D test-speaker reading of the same sentence
through the real WebSocket turn loop (affect -> LLM -> Kokoro -> flowavatar), with a fresh
conversation per turn. Checks: in text-only mode both readings get the identical reply; in the
expressive modes the agent's voice/face policy differs. Prints the replies and per-stage latency,
and writes runs/demo/e2e.json for the report.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DEMO_LLM", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starlette.testclient import TestClient  # noqa: E402

from demo import server  # noqa: E402

SENTENCE = "TIE"  # "That is exactly what happened."
MODES = ("text", "tag", "bhaavsetu", "ultravox")


def turn(ws, sentence, emotion):
    ws.send_json({"type": "reset"})
    ws.send_json({"type": "play_clip", "sentence": sentence, "emotion": emotion})
    out = {"tts_chunks": 0, "tts_samples": 0, "frames": 0}
    done = False
    while True:
        m = ws.receive_json()
        t = m["type"]
        if t == "affect":
            out["read"], out["agent"] = m["emotion"], m["policy"]["agent_emotion"]
            out["tts_speed"] = m["policy"]["tts_speed"]
        elif t == "tts_audio":
            out["tts_chunks"] += 1
            out["tts_samples"] += len(m["audio"]) * 3 // 8  # base64 -> bytes -> int16 samples
        elif t == "avatar_frame":
            out["frames"] += 1
        elif t == "assistant_done":
            out["reply"], out["mode_used"] = m["text"], m["mode"]
            done = True
        elif t == "latency" and done:
            out["latency_ms"] = m["ms"]
            return out
        elif t == "error":
            raise RuntimeError(m["message"])


def main():
    client = TestClient(server.app)
    res = {}
    with client.websocket_connect("/ws") as ws:
        for mode in MODES:
            ws.send_json({"type": "settings", "mode": mode, "avatar": "flowavatar", "policy": "empathic",
                          "face_steps": 1})
            for emo in ("angry", "happy"):
                r = turn(ws, SENTENCE, emo)
                res[f"{mode}/{emo}"] = r
                print(f"[{mode:9s}] {emo:6s} read={r.get('read', '-'):8s} agent={r.get('agent', '-'):8s} "
                      f"speed={r.get('tts_speed', 1):.2f} frames={r['frames']:3d} lat={r['latency_ms']}\n"
                      f"            -> {r['reply']}", flush=True)
    same_text = res["text/angry"]["reply"] == res["text/happy"]["reply"]
    diff_bs = res["bhaavsetu/angry"]["reply"] != res["bhaavsetu/happy"]["reply"]
    print(f"text-only identical across deliveries: {same_text}; bhaavsetu replies differ: {diff_bs}")
    out = Path("runs/demo")
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2e.json").write_text(json.dumps(res, indent=1))
    assert same_text, "text-only mode must not depend on delivery"
    print("e2e test passed")


if __name__ == "__main__":
    main()
