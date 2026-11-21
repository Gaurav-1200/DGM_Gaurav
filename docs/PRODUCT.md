# BhaavSetu: the product

> *Bhaav* (भाव) means feeling or expression; *Setu* (सेतु) means bridge.
> BhaavSetu is a bridge that carries **how something was said** from the listener to every part of an AI agent that talks back.

## 1. The problem users feel

Voice agents today, from customer-support bots to companion apps, hear the words and miss the tone.

- A customer who says *"Another meeting got added"* in a flat, tired voice gets the same cheerful reply as one who says it with excitement.
- An angry *"That is exactly what happened"* gets an enthusiastic confirmation.
- The avatar smiles through a complaint.

There are two usual ways to fix this, and each has a cost:

| Approach | What breaks |
|---|---|
| **One giant end-to-end speech LLM** (e.g. Ultravox, GPT-4o voice) | Every component is locked to one vendor. Swapping the LLM, the voice or the avatar means retraining. It is expensive to run on-device, and in our measurements it *hears* the emotion but rarely *uses* it (see the [report](REPORT.md), RQ2). |
| **Speech-to-text cascade with an emotion classifier** that pastes "[user is angry]" into the prompt | Six labels cannot express "slightly tired but polite". Classifier errors become confident wrong instructions, and the voice and face still do not follow. |

## 2. What BhaavSetu does

BhaavSetu learns one **compact paralinguistic code z**, a few *nats* of information about the delivery: emotion, arousal and emphasis. It is trained to exclude both the words and the speaker's identity. Every module that talks back reads this same code:

```
                  ┌── transcript t ──────────────────────────────┐
 user voice ──────┤                                              ▼
                  └── q_φ ─► z_user (≈ 4 nats) ─► g_ψ ─► 8 soft tokens ─► frozen LLM ─► reply
                                    │
                                    └─► policy ─► z_agent ─┬─► voice   (Kokoro rate + timbre blend)
                                                           ├─► 3-D avatar (TalkingHead mood)
                                                           └─► neural face (z-conditioned flow matching)
```

- **Small adapters, frozen giants.** The LLM (Llama-3.1-8B), the ASR (Whisper), the TTS (Kokoro) and the 3-D avatar (TalkingHead) are off the shelf and frozen. BhaavSetu adds a small encoder q_φ (0.37 M parameters on top of frozen WavLM-base-plus) and a soft-prompt bridge g_ψ (17 M parameters, almost all in its output layer). The neural face is the one generator we fine-tune: a 14 M-parameter flow-matching DiT with a conditioning MLP c_ω(z) (0.15 M).
- **The bus is measured in nats.** Its capacity C is a training knob, and the report shows how many nats each consumer actually needs.

## 3. Value propositions, each backed by a measurement

| Promise | What it means for a deployment | Evidence |
|---|---|---|
| **Empathy** | The reply, voice and face change with *how* the user spoke, with the same words in. | Conflict-set evaluation in [REPORT §RQ2/RQ3](REPORT.md): emotion recoverability from the reply and the distinct-reply rate, compared with text-only, emotion-tag and Ultravox. |
| **Modularity** | Swap the LLM, the TTS or the avatar without retraining the others. The demo switches LLM mode and avatar live, in one process. | The architecture: every large model is frozen. The Ultravox, text, tag and BhaavSetu modes all run on the *same* Llama weights. |
| **Privacy / edge split** | Only the transcript and a few-nat z need to leave the phone. The raw voice never has to be uploaded. z is not anonymous: on 9 unseen speakers a probe still names the speaker 0.42 of the time (chance 0.11). But that is half of what WavLM features give (0.81), on par with plain pitch/energy statistics, and a few nats are far too little to carry a voiceprint. | Speaker leakage and R–D curves in [REPORT §RQ1](REPORT.md). |
| **Real time** | A per-stage latency budget is shown live, and the neural face runs at 1–4 sampling steps. | Latency readout in the demo; 1/2/4-step results in [REPORT §RQ4](REPORT.md). |

## 4. Personas and scripted scenarios

The demo ships two personas (top-right of the UI). Both use the same model; only the system prompt differs.

**Home companion ("Bhaav")**, from the proposal's motivating example:

| User says | Delivery | Text-only agent | BhaavSetu agent (intended behaviour) |
|---|---|---|---|
| "Another meeting got added." | tired, sad | generic scheduling help | acknowledges the fatigue and offers to help clear time |
| "Another meeting got added." | excited | generic scheduling help | shares the excitement |

**Customer-support agent**, for a consumer-electronics brand:

| User says | Delivery | Desired agent behaviour |
|---|---|---|
| "That is exactly what happened." | angry | de-escalate: apologise and give one concrete next step, in a calm, slower voice with a neutral face |
| "That is exactly what happened." | happy | confirm warmly in a brighter voice with a smiling face |

The **"Same words, different delivery"** panel replays real CREMA-D recordings of 12 fixed sentences, spoken by actors held out from training, in any of six emotions. This makes the comparison reproducible on video: the same sentence goes through each LLM mode.

## 5. Demo walkthrough (≈3 minutes, for the video)

1. **Text only** mode, TalkingHead avatar. Replay *"I think I have a doctor's appointment"* as *sad*, then as *happy*. The replies are identical, because the agent is affect-blind and the affect meter is ignored.
2. Switch to **BhaavSetu z** and replay the same two clips. The reply changes, the meter shows the read emotion and its rate in nats, and the avatar's mood and voice follow the empathic policy (sad → gentle and slower).
3. Switch the **policy** to *Mirror* to show controllability: the agent now copies the user's affect.
4. Switch the **avatar** to *FlowAvatar*. The mouth region is now generated by the z-conditioned flow-matching model. Toggle **1 step / 4 steps** and watch the latency readout.
5. **Ultravox e2e** mode: the end-to-end model hears the raw audio. Compare its replies on the same clips.
6. Use the **microphone** for a live turn. Barge-in works: speaking over the agent cuts it off.

## 6. Roadmap

| Phase | What | Why it is feasible with this design |
|---|---|---|
| Now | English and CREMA-D emotions; Kokoro voice policy; two avatars | delivered (this repo) |
| Next | **Learned expressive TTS**: F5-TTS conditioned on z_agent, distilled to 1–2 steps (MeanFlow). This is the proposal's original block 4. | The face decoder already demonstrates the ℓ_style flow-matching recipe; the TTS uses the same interface. |
| Next | **Indic languages**: IndicWhisper ASR, an Indic LLM, Indic TTS | Only the language-specific modules change; q_φ reads paralinguistics, which transfer largely across languages (to be measured). |
| Later | **On-device q_φ** (0.37 M parameters on top of a 95 M SSL encoder) with only (t, z) uploaded | RQ1 shows a few nats are enough, and that z leaks about half as much speaker identity as SSL features (reduced, not removed). |
| Later | Per-user calibration of z (speaker-normalised affect) | The decoder already conditions on a neutral reference from the same speaker. |

## 7. Limitations a buyer should know

- The emotion set is the six acted CREMA-D categories. Real conversational affect is subtler and less exaggerated.
- The voice channel uses a hand-designed policy, not learned conditioning, so it is the weakest of the three outputs.
- The neural face is a 64×64 mouth crop pasted on a portrait. It is a research prototype, not a production avatar.
- The judge for reply quality is another LLM (Qwen2.5-7B). It is a proxy for human ratings, not a replacement.
