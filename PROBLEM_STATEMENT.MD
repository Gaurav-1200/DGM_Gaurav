
# BhaavSetu: Learning a Compact Paralinguistic Latent Interface for Modular Conversational Agents

**Course Project Proposal — Deep Generative Models**

## 1. The Use Case & Vision

The paradigm of human-computer interaction is rapidly shifting from turn-based text chats to real-time, face-to-face conversational agents. Startups like Tavus, Workmate, and 1mind are already pioneering "AI humans" multimodal video agents that use visual and acoustic cues to converse with emotional intelligence and low latency.

However, this cutting-edge ecosystem is currently optimized for the West. The voices, visual avatars, and native language capabilities rarely reflect the Indian demographic. My long-term vision is to understand those systems thoruoghly and then build a fully localized, real-time multimodal agent adapted to Indian needs: an AI avatar that natively speaks Indic languages, looks culturally representative, and deeply understands the paralinguistic nuances of how Indian users speak (for example, catching the subtle urgency or sarcasm in a Hindi-English mixed sentence).

Consider a user returning home and saying to their screen: *"Oh great. Another meeting got added for tomorrow."* Depending on the delivery, this is either genuine excitement or exhausted sarcasm. An intelligent Indian AI avatar must capture this acoustic emotion, adjust its textual reasoning, dynamically alter its synthetic voice delivery, and physically reflect that emotion in its facial expressions, all in real-time.

## 2. Related Prior Work

There are two major paradigms in the field of multimodal conversational agents.

**The Modular Text Cascade (Speech → ASR → LLM → TTS → Avatar)**
The traditional method connects independent foundation models via text transcripts.

* *The advantage:* Modularity. I can easily swap the ASR for an Indic-specific model like IndicVoices, upgrade the LLM whenever a smarter one is released, or run the ASR on-device while deferring heavy LLM compute to the cloud.
* *The Text Bottleneck:* Once speech is converted to text, crucial paralinguistic features (emotion, hesitation, emphasis) are permanently discarded. The LLM generates an affect-blind response, the TTS invents a generic prosody from scratch, and the visual avatar receives no emotional cue to animate.
* Some systems try to fix this by having the ASR append a text tag like `[user sounds angry]`. However, this is lossy at times and cannot capture the continuous, nuanced spectrum of human voice. Moreover, it provides no gradient path to teach the TTS *how* to reply appropriately.

**End-to-End Omni-Models (Speech-to-Speech)**
To solve the text bottleneck, the open-source community is building end-to-end full-duplex models. For instance, MiniCPM-o 4.5 , Freeze-Omni  are efficient end to end models, yet they are monolithic. I found these to be difficult to train for other languages as well, as they required massive compute for each language, which is expensive and unfeasible for me.

## 3. Motivation: The BhaavSetu Approach

I want to explore a fundamental generative modeling and look for ways to keep the cost-effective modularity of the traditional pipeline but introduce a small, learned generative channel that acts as an "information bridge" to fix the text bottleneck

By solving this core generative problem, I unlock the best of both worlds. I can retain a modular architecture—allowing me to independently plug in Indic-language ASR models, localized LLMs, and culturally accurate visual avatars—while successfully transmitting the continuous spectrum of the user's emotional state across the entire pipeline. This is the critical enabler for scaling culturally representative, real-time AI avatars without requiring massive compute budgets or monolithic model retraining.

## 4. Component Overview

For this project, I plan to build BhaavSetu using a disaggregated multimodal architecture built upon frozen foundation models:

* **Speech Encoder (Whisper/IndicVoices):** Extracts the text transcript and rich acoustic features from the user's raw audio. Start with English and expand to Indic later.
* **Paralinguistic Encoder ($q_\phi$):** A small neural network compressing acoustic features into a low-dimensional generative representation ($z$), focusing strictly on *how* the text was spoken.
* **Language Model (LLM):** A frozen LLM receiving the transcript and the injected paralinguistic representation (via soft prompts) to generate an emotionally appropriate text response.
* **Expressive Decoder (TTS):** A text-to-speech engine conditioned on $z$ to ensure the final audio matches the conversational context.
* **Multimodal Avatar:** \[EXTENSION] A real-time, potrait animator driven by audio, content and emotion latent state z. A lightweight motion network which predicts facial keypoints trajectories conditoned on latent representation and expressive audio. 

![alt text](BlockDiagram.png)

## 5. Technical Logical Blocks

I consider the system to be of following major components, a speech encoder (whisper/indicvoices), Paralinguistic Encoder, LLM, TTS and an animation decoder. 


1. **Speech Encoder (Whisper / IndicVoices)** Using frozen speech encoder to process raw input audio. It extracts the text transcript $t$ and acoustic feature vectors $h$.
2. **Paralinguistic Encoder ($q_\phi$)** Training a probabilistic encoder $q_\phi(z \vert{} h, t)$ to compress acoustic features $h$ into a low-dimensional Gaussian latent space $z$. Optimizing this component using a KL divergence penalty $\beta \cdot \text{KL}(q_\phi(z \vert{} h, t) \Vert{} p(z))$ to control the exact paralinguistic information rate in nats.
3. **LLM Engine**Passing the text transcript $t$ to a frozen language model. Training a soft-prompt mapping network $g_\psi(z)$ to inject $z$ into the LLM embedding space. The learning objective uses a next-token cross-entropy loss $\ell_{\text{content}}$ on target reply text.
4. **Expressive TTS Engine**Conditioning a flow-matching text-to-speech decoder on $z$ and generated text. Training the model using a conditional flow-matching loss $\ell_{\text{style}}$. Applying average-velocity distillation (MeanFlow) to compress synthesis into 1–2 sampling steps for real-time latency.
5. **Animation Decoder**Using an implicit keypoint prediction network driven by audio and $z$. The motion model predicts facial keypoint trajectories. The renderer warps a reference portrait image in real-time to generate matching facial expressions.

## 6. Tentative Evaluation Criteria

I will define the success of this project by evaluating several dimensions:

* **Paralinguistic Responsiveness (Content):** Testing the LLM on a lexical/acoustic conflict set (e.g., sarcastic delivery of neutral text) to ensure text generation reacts to $z$.
* **Paralinguistic Preservation (Delivery & Visuals):** Measuring how well the output audio and generated avatar expressions match the input's emotional intent using emotion classifiers and F0 contour correlation.
* **Speaker Leakage Control:** Verifying via cosine similarity that $z$ captures style, not the user's acoustic identity.
* **Generative Trade-offs:** Plotting the empirical rate-distortion curve (nats vs. emotion accuracy) to determine the exact information budget required.

**Note:** Some of the learning objectives and evaluation metric stated here can change, as I am not completely sure about the implementation details at this point of time and I have used LLM to get these suggested objectives. I hope I will have better understanding about them while doing the project.

## 7. Roadmap & Deliverables

I have divided the project into certain milestones for tracking progress easily.My goal would be to achieve phase 1 during this semester.

### Phase 1: 

*My focus for this semester is strictly on the generative paralinguistic bridge and its mathematical evaluation.*



* **Milestone 1:** Establish the text-only baseline (Speech → ASR → LLM → TTS) and the evaluation harness.
* **Milestone 2:** Implement and train the probabilistic encoder $q_\phi$ and the $\beta$-VAE information bottleneck loop.
* **Milestone 3:** Train LLM soft-prompt injection ($g_\psi$) and TTS conditioning ($c_\omega$) on synthetic emotional dialogue sets.
* **Milestone 4:** Perform 1-2 step flow-matching distillation on the TTS decoder to achieve real-time latency.
* ** Initial End to End Project:** The empirical rate-distortion curve showing paralinguistic transmission rates, ablation studies on decoder distillation, and a real-time browser-based audio demo.

### Phase 2: The Full Vision

*Expanding BhaavSetu into a fully localized, visual, multimodal Indian agent.*

* **Indic Language Expansion:** Replace the foundational components with IndicVoices ASR and localized LLMs to natively support Hindi and regional languages.
* **Visual Avatar Integration:** Wire the 1-2 step distilled audio output into an off-the-shelf latent lip-sync model to generate real-time, culturally accurate facial expressions.
* **On-Device Disaggregation:** Port the lightweight components (Encoder, Paralinguistic interface, fast-path small LLM) to TensorRT for edge-device execution.