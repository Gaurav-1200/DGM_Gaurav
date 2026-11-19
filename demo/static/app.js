// BhaavSetu demo client: mic -> WS (16 kHz int16) ; WS -> TalkingHead 3D or FlowAvatar canvas + audio.
import { TalkingHead } from '/static/vendor/talkinghead.mjs';
import { HeadAudio } from '/static/vendor/headaudio.min.mjs';

const EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad'];
const V = '/static/vendor/';
const $ = (id) => document.getElementById(id);
let CFG = null, ws = null, settings = {};
let currentTurn = 0;

// ---------------------------------------------------------------- UI wiring
function setStatus(s) { $('status').textContent = s; }

function buildMeter() {
  const m = $('meter');
  for (const e of EMOTIONS) {
    m.insertAdjacentHTML('beforeend',
      `<span>${e}</span><span class="bar"><i id="bar-${e}" style="background:var(--${e})"></i></span>` +
      `<span id="pct-${e}" style="text-align:right;font-variant-numeric:tabular-nums">–</span>`);
  }
}

function applySettings(s) {
  settings = s;
  document.querySelectorAll('.seg').forEach((seg) => {
    const key = seg.dataset.key;
    seg.querySelectorAll('button').forEach((b) => b.classList.toggle('on', String(s[key]) === b.dataset.v));
  });
  const fa = s.avatar === 'flowavatar';
  $('avatar').style.visibility = fa ? 'hidden' : 'visible';
  $('face-canvas').style.display = fa ? 'block' : 'none';
  $('stage-tag').textContent = fa ? 'FlowAvatar · z-conditioned flow matching' : 'TalkingHead 3D';
  if (fa) drawPortrait();
}

document.querySelectorAll('.seg').forEach((seg) => {
  seg.addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b) return;
    const key = seg.dataset.key;
    const val = key === 'face_steps' ? Number(b.dataset.v) : b.dataset.v;
    send({ type: 'settings', [key]: val });
  });
});
$('reset-btn').onclick = () => { send({ type: 'reset' }); $('conv').innerHTML = ''; };

function send(o) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); }

// ---------------------------------------------------------------- conversation log
let assistantEl = null;
function addUser(text) {
  const d = document.createElement('div');
  d.className = 'u';
  d.innerHTML = '<b>You:</b> ';
  d.append(text || '(no transcript)');
  $('conv').appendChild(d);
  assistantEl = null;
  $('conv').scrollTop = 1e9;
}
function addDelta(t) {
  if (!assistantEl) {
    assistantEl = document.createElement('div');
    assistantEl.className = 'a';
    assistantEl.dataset.text = '';
    $('conv').appendChild(assistantEl);
  }
  assistantEl.dataset.text += t;
  assistantEl.textContent = assistantEl.dataset.text;
  $('conv').scrollTop = 1e9;
}
function finishReply(mode, text) {
  if (assistantEl && text) assistantEl.textContent = text;  // final text, stage directions stripped
  if (assistantEl) assistantEl.insertAdjacentHTML('beforeend', `<span class="chip">${mode}</span>`);
  assistantEl = null;
}

function showAffect(d) {
  for (const e of EMOTIONS) {
    const p = d.probs[e] || 0;
    $('bar-' + e).style.width = (100 * p).toFixed(0) + '%';
    $('pct-' + e).textContent = (100 * p).toFixed(0) + '%';
  }
  $('kl').textContent = d.kl_nats.toFixed(2);
  $('user-emo').textContent = d.emotion;
  $('agent-emo').textContent = d.expressive ? d.policy.agent_emotion : 'neutral (affect-blind mode)';
  $('voice').textContent = d.expressive
    ? `×${d.policy.tts_speed.toFixed(2)}${d.policy.tts_blend ? ' + ' + d.policy.tts_blend : ''}` : 'default';
  if (head) {
    try { head.setMood(d.expressive ? d.policy.agent_emotion : 'neutral'); } catch (e) { /* unknown mood */ }
  }
}

function showLatency(ms) {
  const names = { asr: 'ASR', z: 'q_φ → z', llm_first_token: 'LLM first token', tts_first: 'TTS 1st sentence',
                  face_first: 'face 1st chunk' };
  $('lat').innerHTML = Object.entries(ms).map(([k, v]) => `<span>${names[k] || k} <b>${v}</b></span>`).join('');
}

// ---------------------------------------------------------------- audio out (FlowAvatar mode + user clips)
let outCtx = null, playhead = 0, sources = [];
function ensureOutCtx() {
  if (!outCtx) outCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (outCtx.state === 'suspended') outCtx.resume();
  return outCtx;
}
function b64ToI16(b64) {
  const bin = atob(b64);
  const out = new Int16Array(bin.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = (bin.charCodeAt(2 * i) & 255) | ((bin.charCodeAt(2 * i + 1) & 255) << 8);
  return out;
}
function playPcm(i16, rate) {
  const ctx = ensureOutCtx();
  const buf = ctx.createBuffer(1, i16.length, rate);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  playhead = Math.max(playhead, ctx.currentTime + 0.05);
  src.start(playhead);
  playhead += buf.duration;
  sources.push(src);
  src.onended = () => { sources = sources.filter((x) => x !== src); };
}
function stopPcm() {
  for (const s of sources) { try { s.stop(); } catch (e) { /* already stopped */ } }
  sources = [];
  playhead = 0;
}

// ---------------------------------------------------------------- FlowAvatar canvas
const canvas = $('face-canvas');
const c2d = canvas.getContext('2d');
let portrait = null, latestFrame = null;
function drawPortrait() {
  if (portrait && portrait.complete) c2d.drawImage(portrait, 0, 0, canvas.width, canvas.height);
}
(function loop() {
  if (latestFrame && portrait && CFG.portrait) {
    const jpg = latestFrame;
    latestFrame = null;
    const img = new Image();
    img.onload = () => {
      drawPortrait();
      const p = CFG.portrait, s = canvas.width / p.w;
      c2d.drawImage(img, p.x0 * s, p.y0 * s, p.side * s, p.side * s);
    };
    img.src = 'data:image/jpeg;base64,' + jpg;
  }
  requestAnimationFrame(loop);
})();

// ---------------------------------------------------------------- TalkingHead 3D
let head = null, headReady = null;
function initHead() {
  if (headReady) return headReady;
  headReady = (async () => {
    head = new TalkingHead($('avatar'), { lipsyncModules: ['en'], lipsyncLang: 'en', jars: true, foot: true,
                                          cameraView: 'upper' });
    await head.showAvatar({ url: CFG.avatarUrl, body: 'F', avatarMood: 'neutral' });
    await head.streamStart({ lipsyncType: 'visemes', sampleRate: CFG.ttsRate }, () => {}, () => {});
    if (head.audioCtx.state === 'suspended') await head.audioCtx.resume();
    await head.audioCtx.audioWorklet.addModule(V + 'headworklet.min.mjs');
    const ha = new HeadAudio(head.audioCtx, { visemeMinMs: 120 });
    await ha.loadModel(V + 'model-en-mixed.bin');
    // HeadAudio taps the analyser branch as a pure sink; delay the audible branch by its ~100 ms latency.
    head.audioSpeechGainNode.connect(ha);
    head.audioSpeechGainNode.disconnect(head.audioReverbNode);
    const delay = new DelayNode(head.audioCtx, { delayTime: 0.1 });
    head.audioStreamGainNode.disconnect(head.audioReverbNode);
    head.audioStreamGainNode.connect(delay);
    delay.connect(head.audioReverbNode);
    ha.onvalue = (k, v) => { if (head.mtAvatar[k]) Object.assign(head.mtAvatar[k], { newvalue: v, needsUpdate: true }); };
    head.opt.update = ha.update.bind(ha);
    return head;
  })().catch((e) => { headReady = null; setStatus('avatar error: ' + (e.message || e)); throw e; });
  return headReady;
}

function interruptAll() {
  if (head) { try { head.streamInterrupt(); } catch (e) { /* not streaming */ } }
  stopPcm();
  latestFrame = null;
  drawPortrait();
}

// ---------------------------------------------------------------- WS protocol
function handle(d) {
  if (typeof d.turn === 'number' && d.turn < currentTurn) return;  // stale turn
  switch (d.type) {
    case 'settings': delete d.type; applySettings(d); break;
    case 'status':
      if (typeof d.turn === 'number') currentTurn = d.turn;
      setStatus({ listening: 'listening', user_speaking: 'you are speaking…', thinking: 'thinking…' }[d.state] || d.state);
      break;
    case 'interrupt': currentTurn = d.turn; interruptAll(); break;
    case 'affect': showAffect(d); break;
    case 'user_audio': playPcm(b64ToI16(d.audio), d.sample_rate); break;
    case 'user_transcript': addUser(d.text); break;
    case 'assistant_delta': addDelta(d.text); break;
    case 'assistant_done': finishReply(d.mode, d.text); break;
    case 'latency': showLatency(d.ms); break;
    case 'tts_audio':
      if (settings.avatar === 'talkinghead' && head) head.streamAudio({ audio: b64ToI16(d.audio).buffer });
      else playPcm(b64ToI16(d.audio), d.sample_rate);
      break;
    case 'tts_end': if (settings.avatar === 'talkinghead' && head) head.streamNotifyEnd(); break;
    case 'avatar_frame': if (settings.avatar === 'flowavatar') latestFrame = d.jpg; break;
    case 'error': setStatus('error: ' + d.message); break;
  }
}

function connect() {
  ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => setStatus('connected');
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => setStatus('disconnected — reload');
}

// ---------------------------------------------------------------- mic
let mic = null;
async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true,
                                                                       noiseSuppression: true } });
  const ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(2048, 1, 1);
  const mute = ctx.createGain(); mute.gain.value = 0;
  proc.onaudioprocess = (e) => {
    if (!ws || ws.readyState !== 1) return;
    const x = e.inputBuffer.getChannelData(0), r = ctx.sampleRate / 16000;
    const n = Math.floor(x.length / r), out = new Int16Array(n);
    for (let i = 0; i < n; i++) { const v = Math.max(-1, Math.min(1, x[Math.floor(i * r)])); out[i] = v * 32767; }
    ws.send(out.buffer);
  };
  src.connect(proc); proc.connect(mute); mute.connect(ctx.destination);
  mic = { stream, ctx, proc, src };
  send({ type: 'mic_on' });
  $('mic-btn').textContent = 'Stop microphone';
  $('mic-btn').classList.add('live');
}
function stopMic() {
  mic.proc.disconnect(); mic.src.disconnect(); mic.stream.getTracks().forEach((t) => t.stop()); mic.ctx.close();
  mic = null;
  $('mic-btn').textContent = 'Start microphone';
  $('mic-btn').classList.remove('live');
}
async function gesture() {  // audio contexts and the 3D avatar need a user gesture
  ensureOutCtx();
  try { await initHead(); } catch (e) { /* status already shows the error */ }
}
$('mic-btn').onclick = async () => {
  await gesture();
  try { if (mic) stopMic(); else await startMic(); } catch (e) { setStatus('mic error: ' + e.message); }
};

// ---------------------------------------------------------------- boot
(async () => {
  CFG = await (await fetch('/config')).json();
  buildMeter();
  const sel = $('sentence');
  for (const [code, text] of Object.entries(CFG.sentences)) sel.insertAdjacentHTML('beforeend', `<option value="${code}">${text}</option>`);
  for (const e of EMOTIONS) {
    const b = document.createElement('button');
    b.className = 'ghost';
    b.textContent = e;
    b.style.borderColor = `var(--${e})`;
    b.onclick = async () => { await gesture(); send({ type: 'play_clip', sentence: sel.value, emotion: e }); };
    $('emo-btns').appendChild(b);
  }
  if (CFG.portrait) {
    portrait = new Image();
    portrait.onload = drawPortrait;
    portrait.src = CFG.portrait.url;
  }
  if (!CFG.llm) setStatus('LLM not loaded (DEMO_LLM=0)');
  connect();
})();
