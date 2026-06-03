"""
Feature Extractor for DFoT Audio model.
Handles text encoding (T5/Qwen3) and audio encoding (AudioVAE, Qwen3-Omni).
"""

import os
from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from transformers import T5EncoderModel, AutoTokenizer, AutoModelForCausalLM

from transformers import Qwen3OmniMoeProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from transformers import T5GemmaModel

from .audiovae.inference import load_model_from_config
from .audiovae.audiovae_utils import get_hparams_from_file
from .audiovae.distributions import DiagonalGaussianDistribution

class AudioVAEWrapper(nn.Module):
    """Wrapper for AudioVAE model."""

    def __init__(self, ckpt_path: str, config_path: Optional[str] = None):
        super().__init__()
        if config_path is None:
            config_path = os.path.join(os.path.dirname(ckpt_path), "config.yaml")

        # Load config
        self.hps = get_hparams_from_file(config_path)

        # Load model using proper config-based loading
        self.vae = self._load_vae_model(ckpt_path)
        if self.vae is not None:
            self.vae.eval()
            for param in self.vae.parameters():
                param.requires_grad = False

    def _load_vae_model(self, ckpt_path):
        """Load AudioVAE model from checkpoint using proper config."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        try:
            # Use the proper loading function from inference.py
            model = load_model_from_config(
                hps=self.hps,
                checkpoint_path=ckpt_path,
                ver='vae', 
                device=device
            )
            return model
        except Exception as e:
            print(f"[Warning] Could not load AudioVAE from {ckpt_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def encode_audio(self, x) -> torch.Tensor:
        assert self.vae is not None, 'VAE is not loaded'
        x = self.vae.encode_to_dist(x)
        dist = DiagonalGaussianDistribution(x)
        latent = dist.sample()
        
        return latent

    def decode(self, z):
        return self.vae.decode(z)

    def train(self, mode: bool):
        return super().train(False)

    @property
    def device(self):
        return next(self.vae.parameters()).device if self.vae is not None else torch.device('cuda')


class FeaturesUtils(nn.Module):
    """
    Unified feature extraction utilities for DFoT Audio.
    Handles:
    - Text encoding (T5 or Qwen3)
    - Audio encoding (AudioVAE)
    - Qwen3-Omni audio features (for REPA loss)
    """

    def __init__(
        self,
        *,
        audiovae_ckpt: Optional[str] = None,
        max_text_length: int = 350,
        compile_audiovae: bool = False,
        pad_to_max_length: bool = True,
        text_encoder_for_gen: str = 't5',
        text_encoder_dim: int = 1024,
        use_qwen3_audio_encoder: bool = True,
        qwen3_model_path: str = './ext_weights/Qwen3-4B-Instruct-2507',
        t5_model_path: str = './ext_weights/t5gemma-l-l-ul2-it',
        qwen3_omni_encoder_path: str = './ext_weights/Qwen3-Omni-AudioEncoder',
        qwen3_omni_model_path: str = './ext_weights/Qwen3-Omni-30B-A3B-Instruct',
    ):
        super().__init__()

        self.text_encoder_for_gen = text_encoder_for_gen
        self.max_text_length = max_text_length
        self.pad_to_max_length = pad_to_max_length
        self.text_encoder_dim = text_encoder_dim

        # === Text Encoder ===
        if text_encoder_for_gen == 'qwen3':
            self.qwen3_tokenizer = AutoTokenizer.from_pretrained(qwen3_model_path)
            self.qwen3_model = AutoModelForCausalLM.from_pretrained(qwen3_model_path)
            self.qwen3_template = "<|im_start|>system\nComprehend and analyze the provided prompt for the desired audio output, based on the following requirements: 1. Content & Theme: The desired story, style, type, and theme. 2. Audio: 2.1 Speech: Dialogue, Lyrics, Timbre, Tone, Speech Rate, and Emotion. 2.2 Music: Instruments, Style, Melody, Rhythm, Genre, and Emotion. 2.3 Sound Effects: Ambient Sounds, Human Sounds, Animal Sounds, Mechanical Sounds, etc. 3. Integration: Coordinated audio elements (Speech, Music, Sound Effects) to enhance narrative, emotion, and overall experience.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
            self.prompt_template_encode_start_idx = 143

        elif text_encoder_for_gen == 't5':
            self.t5_tokenizer = AutoTokenizer.from_pretrained(t5_model_path)
            self.t5_model = T5GemmaModel.from_pretrained(t5_model_path).encoder
            
        # === AudioVAE ===
        if audiovae_ckpt is not None:
            self.audiovae = AudioVAEWrapper(audiovae_ckpt)
        else:
            self.audiovae = None

        # === Qwen3-Omni Audio Encoder (for REPA) ===
        if use_qwen3_audio_encoder:
            self.audio_processor = Qwen3OmniMoeProcessor.from_pretrained(qwen3_omni_model_path)
            self.audio_tower = Qwen3OmniMoeAudioEncoder.from_pretrained(qwen3_omni_encoder_path)
        else:
            self.audio_processor = None
            self.audio_tower = None

        if compile_audiovae and self.audiovae is not None:
            self.audiovae.vae = torch.compile(self.audiovae.vae.to(torch.bfloat16), mode="max-autotune")

    def train(self, mode: bool):
        return super().train(False)

    @property
    def device(self):
        if self.text_encoder_for_gen == 't5':
            return next(self.t5_model.parameters()).device
        return next(self.qwen3_model.parameters()).device

    @property
    def dtype(self):
        if self.text_encoder_for_gen == 't5':
            return next(self.t5_model.parameters()).dtype
        return next(self.qwen3_model.parameters()).dtype

    def _get_feat_extract_output_lengths(self, input_lengths):
        """Compute output length after audio feature extraction."""
        input_lengths_leave = input_lengths % 100
        feat_lengths = (input_lengths_leave - 1) // 2 + 1
        output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
        return output_lengths

    @torch.inference_mode()
    def encode_t5_text(self, text: List[str], layer_indices: Optional[List[int]] = None):
        """
        Encode text using T5 encoder.

        Args:
            text: List of text strings
            layer_indices: Which layer outputs to use (e.g., [-1] for last layer)

        Returns:
            prompt_embeds: [B, L, D] text features
            text_lens: [B] actual lengths
        """
        inputs = self.t5_tokenizer(
            text, truncation=True, max_length=self.max_text_length,
            padding="longest", return_tensors="pt"
        ).to(self.device)

        text_lens = inputs.attention_mask.sum(dim=1)

        outputs = self.t5_model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            output_hidden_states=True if layer_indices is not None else False,
        )

        if layer_indices is None:
            prompt_embeds = outputs.last_hidden_state
        else:
            all_hidden_states = outputs.hidden_states
            num_layers = len(all_hidden_states)
            selected_features = []
            for idx in layer_indices:
                actual_idx = idx if idx >= 0 else num_layers + idx
                if 0 <= actual_idx < num_layers:
                    selected_features.append(all_hidden_states[actual_idx])
            if len(selected_features) > 1:
                prompt_embeds = torch.stack(selected_features).mean(dim=0)
            else:
                prompt_embeds = selected_features[0]

        return prompt_embeds, text_lens.to(torch.long)

    @torch.inference_mode()
    def encode_qwen_text(self, text: List[str], layer_indices: List[int] = None):
        """
        Encode text using Qwen3 encoder.

        Args:
            text: List of text strings
            layer_indices: Which layer outputs to use

        Returns:
            prompt_embeds: [B, L, D] text features
            text_lens: [B] actual lengths
        """
        if layer_indices is None:
            layer_indices = [-1]

        drop_idx = self.prompt_template_encode_start_idx
        txt = [self.qwen3_template.format(t) for t in text]
        model_inputs = self.qwen3_tokenizer(
            txt, max_length=drop_idx + self.max_text_length,
            padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)

        encoder_hidden_states = self.qwen3_model(
            input_ids=model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            output_hidden_states=True,
        )
        hidden_states = encoder_hidden_states.hidden_states

        num_hidden_layers = len(hidden_states) - 1
        selected_layers = []
        for idx in layer_indices:
            real_idx = idx if idx >= 0 else num_hidden_layers + idx + 1
            selected_layers.append(hidden_states[real_idx])

        fused_hidden = torch.stack(selected_layers).mean(dim=0)
        full_attention_mask = model_inputs.attention_mask
        target_mask = full_attention_mask[:, drop_idx:]
        text_lens = target_mask.sum(dim=1)

        if self.pad_to_max_length:
            split_hidden_states = self._extract_masked_hidden(fused_hidden, full_attention_mask)
            split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
            max_seq_len = self.max_text_length
            prompt_embeds = torch.stack([
                torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))])
                for u in split_hidden_states
            ])
        else:
            prompt_embeds = fused_hidden[:, drop_idx:]

        return prompt_embeds, text_lens.to(torch.long)

    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        return torch.split(selected, valid_lengths.tolist(), dim=0)

    @torch.inference_mode()
    def encode_audio(self, x) -> torch.Tensor:
        """Encode audio waveform to latent."""
        assert self.audiovae is not None, 'AudioVAE is not loaded'
        latent = self.audiovae.encode_audio(x)
        return latent

    @torch.inference_mode()
    def get_empty_text_features(self, seq_len: int = None) -> torch.Tensor:
        """Get text features for an empty string (used for CFG)."""
        if seq_len is None:
            seq_len = self.max_text_length
        empty_text = ""
        if self.text_encoder_for_gen == 't5':
            features, _ = self.encode_t5_text([empty_text])
        else:
            features, _ = self.encode_qwen_text([empty_text])
        return features[0, :seq_len]  # [seq_len, text_dim]

    @torch.inference_mode()
    def get_audio_features(self, audios: List):
        """
        Extract audio features using Qwen3-Omni audio encoder.
        Used for REPA loss computation.

        Args:
            audios: List of audio arrays (numpy or torch)

        Returns:
            audio_features_padded: [B, T, D] audio features
        """
        if self.audio_tower is None:
            return None

        text = ''
        inputs = self.audio_processor(text=text, audio=audios, return_tensors="pt", padding=True)
        input_features = inputs['input_features'].to(self.device).to(self.dtype)
        feature_attention_mask = inputs['feature_attention_mask'].to(self.device)

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
        else:
            audio_feature_lengths = None

        feature_lens = audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
        audio_outputs = self.audio_tower(input_features, feature_lens=feature_lens.long())
        audio_features = audio_outputs.last_hidden_state
        output_lengths = self._get_feat_extract_output_lengths(feature_lens)

        split_sizes = output_lengths.tolist()
        audio_features_list = audio_features.split(split_sizes, dim=0)
        audio_features_padded = torch.nn.utils.rnn.pad_sequence(
            audio_features_list, batch_first=True, padding_value=0.0
        )
        return audio_features_padded

    def decode_audio(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to audio waveform."""
        assert self.audiovae is not None, 'AudioVAE is not loaded'
        return self.audiovae.decode(latent)