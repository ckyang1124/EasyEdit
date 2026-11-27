"""Embeds audio clips with each LALM's own audio encoder.

Encoders:
  * DeSTA2.5: the frozen openai/whisper-large-v3 encoder, run exactly as
    DeSTA2.5's forward_whisper does (full 30 s window, no attention mask).
    DeSTA2.5's connector reads the outputs of layers 7, 15, 23 and 31 (before
    the final layer norm), so those four layers are used.
  * Qwen2-Audio: the model's own audio tower, last hidden state.
  * AF3: the model's AF-Whisper audio tower, last hidden state.

Each layer is mean-pooled over the valid (non-padded) frames of the clip. For
DeSTA2.5 the four pooled layers are each L2-normalised and concatenated, so
the cosine similarity of two embeddings equals the mean of their four
per-layer cosine similarities.

Usage:
  python embed_audio.py <DeSTA2.5|Qwen2-Audio|AF3>

Every clip referenced by the single-edit test metadata is embedded, which
covers each edit's reliability clip and its Intra-Loc probe clip. Each clip is
embedded independently, so its embedding does not depend on the other clips.
"""

from collections.abc import Callable
import json
import math
import os
import re
import sys

import librosa
import numpy as np
import torch
import transformers
from transformers import masking_utils

ROOT = "/work/b10902133/data/lalm-knowledge-editing"
WAV_DIR = f"{ROOT}/dataset/audio_wavs"
META_DIR = f"{ROOT}/dataset/metadata/test"
CACHE_DIR = f"{ROOT}/EasyEdit/.cache"
OUT_DIR = "outputs/emb"
ATTRS = ("Animal", "Emotion", "Language")
SAMPLE_RATE = 16000
MAX_SECONDS = 30
BATCH_SIZE = 32
# Whisper layers read by DeSTA2.5's Q-former (config.target_layer_ids).
DESTA_LAYER_IDS = (7, 15, 23, 31)


def strip_option_label(answer: str) -> str:
    """Removes a leading option tag such as "(b) " from an answer string."""
    return re.sub(r"^\([a-z]\)\s*", "", answer).strip()


def collect_test_clips() -> dict[str, tuple[str, str]]:
    """Collects labeled clips referenced by the single-edit test metadata.

    Returns:
      A dict mapping an absolute wav path to an (attribute, concept) tuple.
    """
    items = {}
    for attr in ATTRS:
        with open(f"{META_DIR}/{attr}.json") as f:
            meta = json.load(f)
        for record in meta:
            src = strip_option_label(record["original_answer"])
            items[f"{WAV_DIR}/{attr}/{record['file']}"] = (attr, src)
            for gen in record["generality"]:
                items[f"{WAV_DIR}/{attr}/{gen['file']}"] = (attr, src)
            for loc in record["locality"]["audio"]:
                if loc["track"] == attr:
                    label = strip_option_label(loc["answer"])
                    items[f"{WAV_DIR}/{attr}/{loc['file']}"] = (attr, label)
    return items


def _qwen2_audio_attention_mask(
    encoder: torch.nn.Module, features: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Builds the audio-tower attention mask exactly as Qwen2-Audio does.

    Mirrors Qwen2AudioForConditionalGeneration.forward (transformers 5.0):
    padded positions after the stride-2 conv are masked so valid frames do not
    attend to padding.

    Args:
      encoder: The Qwen2-Audio audio tower.
      features: Padded log-mel features, shape (B, n_mels, 3000).
      mask: Mel-frame attention mask from the feature extractor, shape
        (B, 3000).

    Returns:
      A 4D attention mask accepted by the audio tower.
    """
    feat_lengths, _ = encoder._get_feat_extract_output_lengths(  # pylint: disable=protected-access
        mask.sum(-1)
    )
    batch_size, _, max_mel_len = features.shape
    max_seq_len = (max_mel_len - 2) // 2 + 1
    seq_range = torch.arange(
        max_seq_len, dtype=feat_lengths.dtype, device=feat_lengths.device
    ).unsqueeze(0).expand(batch_size, max_seq_len)
    mask_2d = (seq_range < feat_lengths.unsqueeze(1)).to(torch.long)
    dummy_embeds = torch.zeros(
        (batch_size, max_seq_len, 1), dtype=features.dtype,
        device=features.device,
    )
    return masking_utils.create_bidirectional_mask(
        config=encoder.config, input_embeds=dummy_embeds,
        attention_mask=mask_2d,
    )


def _desta_whisper_layers(
    encoder: torch.nn.Module, features: torch.Tensor
) -> torch.Tensor:
    """Runs Whisper as DeSTA2.5's forward_whisper does and keeps its layers.

    Mirrors desta/models/modeling_desta25.py (connector_mode "qformer_1"):
    conv front-end, positional embeddings, then every encoder layer with no
    attention mask, collecting the raw output of each layer in
    DESTA_LAYER_IDS. The final encoder layer norm is not applied.

    Args:
      encoder: The Whisper encoder.
      features: Padded log-mel features, shape (B, n_mels, 3000).

    Returns:
      Hidden states of shape (B, len(DESTA_LAYER_IDS), T, D).
    """
    embeds = torch.nn.functional.gelu(encoder.conv1(features))
    embeds = torch.nn.functional.gelu(encoder.conv2(embeds)).permute(0, 2, 1)
    max_positions = encoder.config.max_source_positions
    hidden = embeds + encoder.embed_positions.weight[:max_positions, :]
    kept = []
    for idx, layer in enumerate(encoder.layers):
        hidden = layer(hidden, attention_mask=None)[0]
        if idx in DESTA_LAYER_IDS:
            kept.append(hidden)
    out = torch.stack(kept, dim=1)
    # Guards against a layer API that returns a tensor instead of a tuple,
    # where [0] above would silently pick the first batch item.
    assert out.shape[:3] == (
        features.shape[0], len(DESTA_LAYER_IDS), max_positions
    ), out.shape
    return out


def load_encoder(
    name: str,
) -> tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
           transformers.WhisperFeatureExtractor]:
    """Loads the audio encoder used by one LALM.

    Args:
      name: One of "DeSTA2.5", "Qwen2-Audio" or "AF3".

    Returns:
      A tuple (encode, feature_extractor). encode(features, mask) maps padded
      log-mel features of shape (B, n_mels, 3000) and their frame mask to
      hidden states of shape (B, L, T, D) spanning the full 30 s window, where
      L is the number of layers kept (4 for DeSTA2.5, 1 otherwise).

    Raises:
      ValueError: If name is not a known model.
    """
    if name == "DeSTA2.5":
        model_id = "openai/whisper-large-v3"
        encoder = transformers.WhisperModel.from_pretrained(
            model_id, cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16
        ).encoder
        extractor = transformers.WhisperFeatureExtractor.from_pretrained(
            model_id, cache_dir=CACHE_DIR
        )
    elif name == "Qwen2-Audio":
        model_id = "Qwen/Qwen2-Audio-7B-Instruct"
        model = transformers.Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16
        )
        encoder = model.audio_tower
        extractor = transformers.AutoProcessor.from_pretrained(
            model_id, cache_dir=CACHE_DIR
        ).feature_extractor
    elif name == "AF3":
        model_id = "nvidia/audio-flamingo-3-hf"
        model = (
            transformers.AudioFlamingo3ForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16
            )
        )
        encoder = model.audio_tower
        extractor = transformers.AutoProcessor.from_pretrained(
            model_id
        ).feature_extractor
    else:
        raise ValueError(f"Unknown model name: {name!r}")
    encoder.cuda().eval()

    def encode(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # AF3 and Qwen2-Audio mask padded frames at inference time; DeSTA2.5
        # runs Whisper on the full 30 s padded window without a mask.
        if name == "AF3":
            out = encoder(features, input_features_mask=mask).last_hidden_state
            return out.unsqueeze(1)
        if name == "Qwen2-Audio":
            attn = _qwen2_audio_attention_mask(encoder, features, mask)
            out = encoder(features, attention_mask=attn).last_hidden_state
            return out.unsqueeze(1)
        return _desta_whisper_layers(encoder, features)

    return encode, extractor


@torch.no_grad()
def embed_clips(name: str, paths: list[str]) -> np.ndarray:
    """Embeds clips with one model's encoder.

    Args:
      name: Model name accepted by load_encoder.
      paths: Wav paths to embed.

    Returns:
      A float32 array of shape (len(paths), L * D).
    """
    encode, extractor = load_encoder(name)
    max_samples = MAX_SECONDS * SAMPLE_RATE
    embeddings = []
    for start in range(0, len(paths), BATCH_SIZE):
        batch = [
            librosa.load(p, sr=SAMPLE_RATE)[0][:max_samples]
            for p in paths[start:start + BATCH_SIZE]
        ]
        inputs = extractor(
            batch, sampling_rate=SAMPLE_RATE, return_tensors="pt",
            padding="max_length", return_attention_mask=True,
        )
        hidden = encode(
            inputs.input_features.cuda().to(torch.bfloat16),
            inputs.attention_mask.cuda(),
        ).float()  # (B, L, T, D)
        num_layers, num_frames = hidden.shape[1], hidden.shape[2]
        for j, wav in enumerate(batch):
            valid = max(1, math.ceil(num_frames * len(wav) / max_samples))
            pooled = hidden[j, :, :valid].mean(1)  # (L, D)
            if num_layers > 1:
                # Equal weight per layer: cosine of the concatenation is then
                # the mean of the per-layer cosines.
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
            embeddings.append(pooled.flatten().cpu().numpy())
        print(f"{name}: {start + len(batch)}/{len(paths)}", flush=True)
    return np.stack(embeddings)


def main(argv: list[str]) -> None:
    name = argv[1]
    items = collect_test_clips()
    paths = sorted(items)
    embeddings = embed_clips(name, paths)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(
        f"{OUT_DIR}/{name}.npz",
        emb=embeddings,
        paths=np.array(paths),
        attr=np.array([items[p][0] for p in paths]),
        label=np.array([items[p][1] for p in paths]),
    )
    print(f"Saved {embeddings.shape} to {OUT_DIR}/{name}.npz")


if __name__ == "__main__":
    main(sys.argv)
