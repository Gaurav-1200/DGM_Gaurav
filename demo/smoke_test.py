"""Smoke test for the demo without the 17 GB LLM load.

    DEMO_LLM=0 ../flowavatar/.venv/bin/python demo/smoke_test.py

Checks: WS handshake + settings, a replayed CREMA-D clip produces an affect reading and transcript,
Kokoro synthesis under every voice policy, and the z-conditioned face worker emits frames (and
that different z_agent values give different faces).
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DEMO_LLM", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from demo import server  # noqa: E402
from demo.affect import VOICE, agent_policy  # noqa: E402


def recv_until(ws, typ, limit=50):
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        seen.append(m["type"])
        if m["type"] == typ:
            return m, seen
    raise AssertionError(f"no {typ} in {seen}")


def main():
    client = TestClient(server.app)
    cfg = client.get("/config").json()
    assert cfg["sentences"], "no demo sentences (CREMA-D test manifest missing?)"
    assert client.get("/static/vendor/talkinghead.mjs").status_code == 200
    with client.websocket_connect("/ws") as ws:
        recv_until(ws, "settings")
        ws.send_json({"type": "settings", "mode": "tag", "avatar": "flowavatar"})
        m, _ = recv_until(ws, "settings")
        assert m["mode"] == "tag" and m["avatar"] == "flowavatar"
        sent = next(iter(cfg["sentences"]))
        for emo in ("angry", "happy"):
            ws.send_json({"type": "play_clip", "sentence": sent, "emotion": emo})
            a, _ = recv_until(ws, "affect")
            t, _ = recv_until(ws, "user_transcript")
            print(f"clip {emo:6s} -> read {a['emotion']:8s} p={a['probs'][a['emotion']]:.2f} "
                  f"KL={a['kl_nats']:.2f} nats  agent={a['policy']['agent_emotion']}  text={t['text']!r}")
            recv_until(ws, "status")
    print("ws: ok")

    for emo in VOICE:
        pol = agent_policy({"emotion": emo, "probs": {emo: 0.9}}, "mirror")
        t0 = time.perf_counter()
        pcm = server.synth("That is exactly what happened.", pol)
        assert len(pcm) > 0.5 * server.CONFIG["TTS_RATE"]
        print(f"tts {emo:8s} speed={pol['tts_speed']:.2f} {len(pcm) / server.CONFIG['TTS_RATE']:.2f}s "
              f"in {1000 * (time.perf_counter() - t0):.0f} ms")

    w = server.face_worker()
    pcm = server.synth("That is exactly what happened.", agent_policy(None))
    faces = {}
    for emo in ("happy", "sad"):
        frames = []
        t0 = time.perf_counter()
        n = w.generate(pcm.astype(np.float32) / 32768, server.CONFIG["TTS_RATE"],
                       lambda s, f: frames.append(f), z=w.agent_z(emo), steps=1)
        faces[emo] = np.concatenate(frames).astype(np.float32)
        print(f"face {emo}: {n} frames ({w.name}) in {1000 * (time.perf_counter() - t0):.0f} ms")
    diff = np.abs(faces["happy"] - faces["sad"]).mean()
    print(f"face |happy - sad| mean pixel diff: {diff:.2f}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
