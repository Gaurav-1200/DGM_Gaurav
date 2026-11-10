# Vendored from flowavatar

`avatar/{cfm,vae,shards,audio_features}.py` and `configs/{cfm,vae}.json` are copied unchanged from my
earlier project **flowavatar** (real-time talking avatar via latent flow matching: face VAE +
audio-conditioned CFM-DiT + reflow), commit `3d522fb`. They are vendored so this repo runs on its own.

BhaavSetu adds the z-conditioning path on top in `bhaavsetu/face/cfm_z.py`; nothing here is edited.
Trained flowavatar weights (`checkpoints/{vae,cfm}`) and CREMA-D shards (`data/processed`) are
read from `$FLOWAVATAR_ROOT` (default: `../flowavatar`).
