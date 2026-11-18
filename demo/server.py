"""BhaavSetu live demo: an emotion-aware, modular voice agent with a talking avatar.

    CUDA_VISIBLE_DEVICES=0 ../flowavatar/.venv/bin/python demo/server.py     # -> http://localhost:5004

Pipeline (one turn):
    mic -> Silero VAD -> utterance
        |- Whisper ASR -> transcript t
        |- WavLM-b+ -> q_phi -> z_user (+ KL in nats, p(e|z))  ---> "affect" message (meter)
        '- LLM, one of four switchable modes:
             ultravox   : end-to-end audio LLM (Ultravox v0.6), reference system
             text       : transcript only (rate R = 0)
             tag        : transcript + predicted emotion word  "[The user sounds angry.] ..."
             bhaavsetu  : transcript + g_psi(z_user) soft prompts in the frozen Llama-3.1-8B
        -> sentence chunks -> Kokoro TTS (speed + style blend from z_agent policy)
        -> avatar, one of two switchable renderers:
             talkinghead: browser 3D head, HeadAudio lip-sync, mood = agent emotion
             flowavatar : server-side z-conditioned flow-matching face (stage 3), z = z_agent

All four LLM modes run on the *same* frozen Llama weights (Ultravox's language model), so the
modes differ only in what crosses the interface. Barge-in: VAD speech start bumps turn_id,
cancels generation and tells the browser to drop queued audio/frames.

Env: BHAAVSETU_GPSI (g_psi checkpoint), BHAAVSETU_FACE (stage-3 face checkpoint),
     ULTRAVOX_DIR, WHISPER_DIR, FLOWAVATAR_ROOT, DEMO_LLM=0 (skip LLM load: smoke tests).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import queue
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers

DEMO = Path(__file__).resolve().parent
REPO = DEMO.parent
ROOT = REPO.parent
os.chdir(REPO)  # runs/ and data/ paths are repo-relative
sys.path.insert(0, str(REPO))

from silero_vad import VADIterator, load_silero_vad  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocket, WebSocketDisconnect  # noqa: E402
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer  # noqa: E402

from bhaavsetu.data.cremad import EMOTIONS  # noqa: E402
from bhaavsetu.data.posteriors import all_posteriors  # noqa: E402
from bhaavsetu.face.cfm_z import FLOWAVATAR_ROOT  # noqa: E402  (also puts vendored flowavatar on sys.path)
from bhaavsetu.llm.prompts import SYSTEM_PROMPT, strip_stage_directions, tag_text  # noqa: E402
from bhaavsetu.models.soft_prompt import build_prompt, splice  # noqa: E402
from demo import voice  # noqa: E402
from demo.affect import AffectEngine, agent_policy  # noqa: E402


for ext, typ in ((".mjs", "text/javascript"), (".glb", "model/gltf-binary"), (".bin", "application/octet-stream")):
    mimetypes.add_type(typ, ext)

CONFIG = {
    "ULTRAVOX_DIR": os.environ.get("ULTRAVOX_DIR", str(ROOT / "ultravox-v0_6-llama-3_1-8b")),
    "WHISPER_DIR": os.environ.get("WHISPER_DIR", str(ROOT / "whisper-large-v3-turbo")),
    "GPSI": os.environ.get("BHAAVSETU_GPSI", "runs/stage2/gpsi_vib_C16/gpsi.pt"),  # highest held-out I-hat (RQ3)
    "VAE": os.environ.get("BHAAVSETU_VAE", "runs/vae/vib_C4/ckpt.pt"),
    # default: the 1-step reflow student (RQ4: 11.5x faster than the 4-step guided teacher, no accuracy loss)
    "FACE": os.environ.get("BHAAVSETU_FACE", next((p for p in ("runs/face/face_vib_C4_reflow/ckpt.pt",
                                                               "runs/face/face_vib_C4/ckpt.pt") if Path(p).exists()),
                                                  "runs/face/face_vib_C4/ckpt.pt")),
    "SAMPLE_RATE": 16000,
    "VAD_FRAME": 512,
    "VAD_THRESHOLD": 0.5,
    "SPEECH_PAD_MS": 30,
    "MIN_UTT_S": 0.4,
    "MAX_UTT_S": 20.0,
    "MAX_NEW_TOKENS": 160,
    "MAX_HISTORY": 12,
    "TTS_RATE": 24000,
    "TTS_VOICE": "af_heart",
    "AVATAR_URL": "/static/vendor/avatars/julia.glb",
    "FACE_FPS": 25,
    "PORT": int(os.environ.get("PORT", 5004)),
}
SR = CONFIG["SAMPLE_RATE"]

PERSONAS = {
    "companion": ("You are Bhaav, a warm home companion. You listen closely to how people sound as well "
                  "as what they say."),
    "support": ("You are a warm, patient customer-support agent for a consumer-electronics brand. Acknowledge "
                "the customer's feelings, never blame them, and offer one clear next step."),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bhaavsetu-demo")

# ---------------------------------------------------------------------------
# Models (loaded once)
# ---------------------------------------------------------------------------
LOAD_LLM = os.environ.get("DEMO_LLM", "1") == "1"
pipe = asr = bridge = None
if LOAD_LLM:
    log.info("loading Ultravox (audio tower + Llama-3.1-8B-Instruct)...")
    pipe = transformers.pipeline("ultravox-pipeline", model=CONFIG["ULTRAVOX_DIR"], trust_remote_code=True,
                                 torch_dtype=torch.bfloat16, device_map={"": 0})
    log.info("loading Whisper ASR...")
    asr = transformers.pipeline("automatic-speech-recognition", model=CONFIG["WHISPER_DIR"],
                                torch_dtype=torch.float16, device_map={"": 0})
    if Path(CONFIG["GPSI"]).exists():
        from bhaavsetu.train.stage2_softprompt import load_bridge

        bridge, gck = load_bridge(CONFIG["GPSI"])
        CONFIG["VAE"] = gck["vae"]
        log.info("g_psi loaded from %s (VAE %s)", CONFIG["GPSI"], CONFIG["VAE"])
    else:
        log.warning("no g_psi checkpoint at %s: bhaavsetu mode falls back to tag mode", CONFIG["GPSI"])

log.info("loading q_phi affect encoder %s", CONFIG["VAE"])
affect_engine = AffectEngine(CONFIG["VAE"])
voice.tts_kokoro.load_tts()

_face = None
_face_lock = threading.Lock()


def face_worker():
    global _face
    with _face_lock:
        if _face is None:
            from demo.face_worker import ZFaceWorker

            _face = ZFaceWorker(CONFIG["FACE"], d_z=affect_engine.d)
            log.info("flowavatar face worker ready (%s)", _face.name)
        return _face


# ---------------------------------------------------------------------------
# Demo clips: CREMA-D test speakers (never seen in training) for reproducible "same words" turns
# ---------------------------------------------------------------------------
def _demo_clips():
    p = Path("data/manifests/cremad_test.jsonl")
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.open()]
    return [r for r in rows if r["intensity"] in ("high", "unspecified")]


DEMO_CLIPS = _demo_clips()


def _annotate_clips(rows):
    """Tag each replay clip with q_phi's own read of it (from the posterior cache, no audio pass), so
    play_clip can prefer clips the encoder reads as the requested emotion. The read during the turn is
    still computed live from the waveform; only the choice of clip is curated (disclosed in REPORT)."""
    try:
        post = all_posteriors(CONFIG["VAE"])
        vae = affect_engine.vae
        with torch.no_grad():
            for r in rows:
                k = post["index"].get(r["id"])
                if k is None or not hasattr(vae, "emo_head"):
                    continue
                pr = vae.emo_head(post["mu"][k: k + 1].to(affect_engine.device)).softmax(-1)[0]
                r["read"] = EMOTIONS[int(pr.argmax())]
                r["read_p"] = float(pr.max())
    except Exception as e:  # noqa: BLE001
        log.warning("could not annotate demo clips: %s", e)
    n_ok = sum(r.get("read") == r["emotion"] for r in rows)
    log.info("demo clips: %d, read correctly by q_phi: %d", len(rows), n_ok)


_annotate_clips(DEMO_CLIPS)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class Session:
    def __init__(self, ws, loop):
        self.ws, self.loop = ws, loop
        self.turn_id = 0
        self.state = "listening"
        self.buf = []
        self.history = []  # plain-text turns [{"role", "content"}]
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.alive = True
        self.settings = {"mode": "bhaavsetu", "avatar": "talkinghead", "policy": "empathic",
                         "persona": "companion", "face_steps": 1}
        self.face_last_emit = 0.0
        self.face_q = None
        self.hold_until = 0.0  # replayed user clip still playing in the browser

    def emit(self, msg):
        if not self.alive:
            return
        try:
            asyncio.run_coroutine_threadsafe(self.ws.send_json(msg), self.loop)
        except Exception:  # noqa: BLE001
            log.exception("emit failed")


class SentenceChunker:
    _END = re.compile(r"[.!?]+(?=\s|$)")

    def __init__(self):
        self.buf = ""

    def push(self, text):
        self.buf += text
        while (m := self._END.search(self.buf)) is not None:
            out, self.buf = self.buf[: m.end()].strip(), self.buf[m.end():]
            if out:
                yield out

    def flush(self):
        out, self.buf = self.buf.strip(), ""
        return out


def clean_for_tts(text):
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\*[^*]*\*|\([^)]*\)", "", text)  # stage directions
    return re.sub(r"[*_`#>]+", "", text).strip()


# ---------------------------------------------------------------------------
# Turn handling
# ---------------------------------------------------------------------------
def on_speech_start(s: Session):
    if s.state == "thinking":
        s.cancel.set()
    s.turn_id += 1
    s.emit({"type": "interrupt", "turn": s.turn_id})
    s.state = "user_speaking"
    s.buf = []
    s.emit({"type": "status", "state": "user_speaking", "turn": s.turn_id})


def on_speech_end(s: Session):
    if s.state != "user_speaking":
        return
    audio = np.concatenate(s.buf).astype(np.float32) / 32768.0 if s.buf else None
    s.buf = []
    if audio is None or len(audio) < SR * CONFIG["MIN_UTT_S"]:
        s.state = "listening"
        s.emit({"type": "status", "state": "listening"})
        return
    start_turn(s, audio)


def start_turn(s: Session, audio, transcript=None):
    s.state = "thinking"
    s.cancel = threading.Event()  # per-turn: a stale generate() keeps seeing its own (set) event
    s.emit({"type": "status", "state": "thinking", "turn": s.turn_id})
    threading.Thread(target=run_turn, args=(s, audio, s.turn_id, transcript), daemon=True).start()


def run_turn(s: Session, audio, turn, transcript=None):
    with s.lock:
        try:
            _run_turn(s, audio, turn, transcript)
        except Exception as e:  # noqa: BLE001
            log.exception("turn failed")
            s.emit({"type": "error", "message": str(e)})
        finally:
            if s.turn_id == turn:
                s.state = "listening"
                s.emit({"type": "status", "state": "listening"})


def _run_turn(s: Session, audio, turn, transcript):
    cfg = dict(s.settings)
    lat = {}
    t0 = time.perf_counter()
    a = affect_engine.read(audio)
    lat["z"] = time.perf_counter() - t0
    expressive = cfg["mode"] in ("tag", "bhaavsetu")
    pol = agent_policy(a if expressive else None, cfg["policy"])
    s.emit({"type": "affect", "turn": turn, "probs": a["probs"], "emotion": a["emotion"],
            "kl_nats": a["kl_nats"], "policy": pol, "expressive": expressive})

    if transcript is None and asr is not None:
        t1 = time.perf_counter()
        transcript = (asr({"raw": audio, "sampling_rate": SR}).get("text") or "").strip()
        lat["asr"] = time.perf_counter() - t1
    transcript = transcript or ""
    s.emit({"type": "user_transcript", "turn": turn, "text": transcript})
    if pipe is None:
        s.emit({"type": "latency", "turn": turn, "ms": {k: round(v * 1000) for k, v in lat.items()}})
        return

    system = SYSTEM_PROMPT + " " + PERSONAS[cfg["persona"]]
    mode = cfg["mode"] if (cfg["mode"] != "bhaavsetu" or bridge is not None) else "tag"
    gen = stream_reply(s, mode, system, transcript, audio, a)
    z_agent = None
    if expressive and cfg["avatar"] == "flowavatar":
        z_agent = face_worker().agent_z(pol["agent_emotion"], pol["intensity"])

    chunker, reply, first = SentenceChunker(), "", None
    t2 = time.perf_counter()

    def speak(sentence):
        if s.turn_id != turn:
            return
        t3 = time.perf_counter()
        pcm = synth(sentence, pol)
        lat.setdefault("tts_first", time.perf_counter() - t3)
        if (wait := s.hold_until - time.monotonic()) > 0:
            time.sleep(wait)
        if len(pcm) and s.turn_id == turn:
            s.emit({"type": "tts_audio", "turn": turn, "sample_rate": CONFIG["TTS_RATE"],
                    "audio": base64.b64encode(pcm.tobytes()).decode("ascii")})
            if cfg["avatar"] == "flowavatar":
                face_frames(s, pcm, turn, z_agent, cfg["face_steps"], lat)

    for piece in gen:
        if s.cancel.is_set() or s.turn_id != turn:
            return
        if first is None and piece.strip():
            first = lat["llm_first_token"] = time.perf_counter() - t2
        reply += piece
        s.emit({"type": "assistant_delta", "turn": turn, "text": piece})
        for sent in chunker.push(piece):
            speak(clean_for_tts(sent))
    tail = chunker.flush()
    if tail:
        speak(clean_for_tts(tail))
    s.emit({"type": "tts_end", "turn": turn})
    reply = strip_stage_directions(reply)  # TTS already skipped them; keep them out of the log + history
    s.history += [{"role": "user", "content": transcript or "[audio message]"},
                  {"role": "assistant", "content": reply}]
    s.history = s.history[-2 * CONFIG["MAX_HISTORY"]:]
    s.emit({"type": "assistant_done", "turn": turn, "text": reply, "mode": mode})
    s.emit({"type": "latency", "turn": turn, "ms": {k: round(v * 1000) for k, v in lat.items()}})


class _Cancel(StoppingCriteria):
    def __init__(self, ev):
        self.ev = ev

    def __call__(self, input_ids, scores, **kw):
        return self.ev.is_set()


def stream_reply(s: Session, mode, system, transcript, audio, affect):
    """Yield reply text pieces from the selected LLM mode (all share the same Llama weights)."""
    tok = pipe.tokenizer
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    common = dict(streamer=streamer, max_new_tokens=CONFIG["MAX_NEW_TOKENS"], do_sample=False,
                  temperature=None, top_p=None, repetition_penalty=1.05, eos_token_id=eos,
                  stopping_criteria=StoppingCriteriaList([_Cancel(s.cancel)]), pad_token_id=tok.eos_token_id)
    if mode == "ultravox":
        turns = [{"role": "system", "content": system}] + s.history + [{"role": "user", "content": "<|audio|>"}]
        inp = pipe.preprocess({"turns": turns, "audio": audio, "sampling_rate": SR})
        inp = {k: (v.to(pipe.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        target, kwargs = pipe.model.generate, dict(**inp, **common)
    else:
        lm = pipe.model.language_model
        if mode == "bhaavsetu":
            prompt = build_prompt(tok, transcript, bridge.k, system=system, history=s.history)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(lm.device)
            with torch.no_grad():
                emb = splice(tok, lm.get_input_embeddings(), ids, bridge(affect["z"][None]))
            kwargs = dict(inputs_embeds=emb, attention_mask=torch.ones_like(ids), **common)
        else:
            text = tag_text(transcript, affect["emotion"]) if mode == "tag" else transcript
            msgs = [{"role": "system", "content": system}] + s.history + [{"role": "user", "content": text}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(lm.device)
            kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), **common)
        target = lm.generate
    th = threading.Thread(target=target, kwargs=kwargs, daemon=True)
    th.start()
    yield from streamer


def synth(text, pol):
    return voice.synth(text, pol, rate=CONFIG["TTS_RATE"], voice=CONFIG["TTS_VOICE"])


def face_frames(s: Session, pcm, turn, z_agent, steps, lat):
    """Queue one TTS chunk for flowavatar; a single per-session thread renders chunks in order."""
    if s.face_q is None:
        s.face_q = queue.Queue()
        threading.Thread(target=_face_loop, args=(s,), daemon=True).start()
    s.face_q.put((pcm, turn, z_agent, steps, lat))


def _face_loop(s: Session):
    import cv2

    w = face_worker()
    while s.alive:
        try:
            pcm, turn, z_agent, steps, lat = s.face_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if s.turn_id != turn:
            continue
        t0, last = time.perf_counter(), -1
        base = max(time.monotonic(), s.face_last_emit)  # continue right after the previous chunk

        def on_chunk(start, frames):
            nonlocal last
            lat.setdefault("face_first", time.perf_counter() - t0)
            for k in range(frames.shape[0]):
                idx = start + k
                if idx <= last or s.turn_id != turn:
                    continue
                last = idx
                if (wait := base + idx / CONFIG["FACE_FPS"] - time.monotonic()) > 0:
                    time.sleep(wait)
                ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(frames[k, :, :, ::-1]),
                                       [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    s.emit({"type": "avatar_frame", "turn": turn, "jpg": base64.b64encode(buf).decode("ascii")})

        try:
            w.generate(pcm.astype(np.float32) / 32768.0, CONFIG["TTS_RATE"], on_chunk, z=z_agent, steps=steps,
                       should_stop=lambda: s.turn_id != turn)
        except Exception:  # noqa: BLE001
            log.exception("face generation failed")
        s.face_last_emit = base + (last + 1) / CONFIG["FACE_FPS"]


# ---------------------------------------------------------------------------
# WebSocket + routes
# ---------------------------------------------------------------------------
def vad_feed(s: Session, vad, pcm16):
    x = pcm16.astype(np.float32) / 32768.0
    step = CONFIG["VAD_FRAME"]
    for i in range(0, len(x) - step + 1, step):
        if s.state == "user_speaking":
            s.buf.append(pcm16[i: i + step])
            if sum(len(b) for b in s.buf) > SR * CONFIG["MAX_UTT_S"]:
                on_speech_end(s)
                return
        ev = vad(x[i: i + step], SR)
        if ev and "start" in ev:
            on_speech_start(s)
            s.buf.append(pcm16[i: i + step])
        elif ev and "end" in ev:
            on_speech_end(s)
            return


def play_clip(s: Session, msg):
    """Run a turn on a CREMA-D test-speaker clip (same words, chosen delivery) instead of the mic."""
    pool = [r for r in DEMO_CLIPS if r["sentence"] == msg.get("sentence") and r["emotion"] == msg.get("emotion")]
    if not pool:
        s.emit({"type": "error", "message": "no clip for that sentence/emotion"})
        return
    read_ok = [r for r in pool if r.get("read") == r["emotion"]]
    r = random.choice(read_ok or pool)
    wav, _ = sf.read(r["wav16"], dtype="float32")
    on_speech_start(s)
    s.emit({"type": "user_audio", "turn": s.turn_id, "sample_rate": SR, "clip": r["id"],
            "audio": base64.b64encode((np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()).decode("ascii")})
    s.hold_until = time.monotonic() + len(wav) / SR + 0.3
    start_turn(s, wav, transcript=r["text"])


async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    s = Session(ws, asyncio.get_running_loop())
    vad = VADIterator(model=load_silero_vad(), threshold=CONFIG["VAD_THRESHOLD"], sampling_rate=SR,
                      speech_pad_ms=CONFIG["SPEECH_PAD_MS"])
    await ws.send_json({"type": "status", "state": "listening"})
    await ws.send_json({"type": "settings", **s.settings})
    try:
        while True:
            data = await ws.receive()
            if data.get("type") == "websocket.disconnect":
                break
            if data.get("bytes"):
                if s.state in ("listening", "user_speaking", "thinking"):
                    pcm = np.frombuffer(data["bytes"], dtype=np.int16)
                    await s.loop.run_in_executor(None, vad_feed, s, vad, pcm)
            elif data.get("text"):
                msg = json.loads(data["text"])
                if msg.get("type") == "settings":
                    s.settings.update({k: v for k, v in msg.items() if k in s.settings})
                    s.emit({"type": "settings", **s.settings})
                elif msg.get("type") == "play_clip":
                    play_clip(s, msg)
                elif msg.get("type") == "reset":
                    s.history = []
                elif msg.get("type") == "mic_on":
                    vad.reset_states()
    except WebSocketDisconnect:
        pass
    finally:
        s.alive = False
        s.cancel.set()
        s.turn_id += 1
        log.info("client disconnected")


def config(request):
    from demo.face_worker import portrait_info
    from scripts.cremad_manifest import SENTENCES

    used = sorted({r["sentence"] for r in DEMO_CLIPS})
    return JSONResponse({"avatarUrl": CONFIG["AVATAR_URL"], "ttsRate": CONFIG["TTS_RATE"],
                         "portrait": portrait_info(), "sentences": {c: SENTENCES[c] for c in used},
                         "llm": pipe is not None, "gpsi": bridge is not None, "vae": CONFIG["VAE"],
                         "personas": list(PERSONAS)})


routes = [
    Route("/", lambda r: FileResponse(DEMO / "static" / "index.html")),
    Route("/config", config),
    Route("/portrait", lambda r: FileResponse(FLOWAVATAR_ROOT / "assets" / "server_portrait.png")),
    WebSocketRoute("/ws", ws_endpoint),
    Mount("/static", StaticFiles(directory=DEMO / "static")),
]
app = Starlette(routes=routes)

if __name__ == "__main__":
    import uvicorn

    log.info("BhaavSetu demo on http://0.0.0.0:%d", CONFIG["PORT"])
    uvicorn.run(app, host="0.0.0.0", port=CONFIG["PORT"])
