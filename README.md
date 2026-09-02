# MUSAudio Inference

Anonymous inference-only release for **MUSAudio: Multi-Source Spatial Audio Generation via MLLM-Based Planning and Flow-Matching**.

This repository keeps only the model definitions and inference utilities needed to generate first-order ambisonics (FOA) spatial audio from a mono waveform and a structured multi-source prompt. Training launchers, private data paths, experiment logs, and local infrastructure configuration are intentionally excluded.

## Repository layout

- `scripts/generate_sp_vae.py` — main text/trajectory-conditioned FOA generation entrypoint.
- `scripts/infer_sp_dacvae_foa_starss.py` — batch inference helper for STARSS-style CSV + WAV pairs.
- `MUSAudio/` — spatial multi-source model, AudioVAE, transformer components, and inference-time helpers.
- `configs/stage2_dacvae_foa_multi.yaml` — anonymized inference configuration.
- `hf_checkpoints/` — placeholder/config directory for checkpoints downloaded from Hugging Face.

## Checkpoints

Hugging Face model repository: **TODO: add Hugging Face URL here**

Expected checkpoint layout after download:

- trained MUSAudio spatial model.
- FOA DACVAE decoder checkpoint.
- mono DACVAE checkpoint used for mono conditioning.
- T5Gemma text encoder.

Download the Hugging Face files into `hf_checkpoints/` and preserve the relative paths above, or override paths with CLI flags.

## Example

```bash
python scripts/generate_sp_vae.py \
  --mono_audio examples/input_mono.wav \
  --structured_prompt examples/prompt.json \
  --output outputs/generated_foa.wav \
  --device cuda
```

The prompt JSON format is illustrated in `examples/prompt.json`.

## Environment

Install dependencies in an environment with PyTorch, torchaudio, transformers, lightning, einops, numpy, and PyYAML. The exact CUDA/PyTorch versions should match your target machine.
