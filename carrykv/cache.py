from __future__ import annotations

import hashlib
import json

import torch
from transformers.cache_utils import DynamicCache


def summary_sha256(token_ids: list[int]) -> str:
    """Hash a canonical integer sequence; text decoding is not injective."""
    payload = json.dumps(token_ids, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def slice_cache(cache: DynamicCache, start: int, end: int) -> DynamicCache:
    """Copy [start:end) from *every* initialized layer, along sequence dim -2."""
    if not 0 <= start < end <= cache.get_seq_length():
        raise ValueError(f"invalid cache slice [{start}:{end}] of {cache.get_seq_length()}")
    result = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        if not layer.is_initialized or layer.get_seq_length() < end:
            raise ValueError(f"layer {layer_idx} is missing requested positions")
        result.update(
            layer.keys[..., start:end, :].contiguous(),
            layer.values[..., start:end, :].contiguous(),
            layer_idx,
        )
    if len(result.layers) != len(cache.layers):
        raise AssertionError("cache layer count changed")
    return result


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rebase_qwen3_cache(
    cache: DynamicCache,
    old_positions: torch.Tensor,
    new_positions: torch.Tensor,
    rotary_embedding,
    config,
) -> DynamicCache:
    """R(new-old) K for Qwen3 default RoPE; V is unchanged.

    Positions are [1, M]. No claim is made for scaled/dynamic RoPE or hybrid models.
    FP32 angle arithmetic is used before casting the stored BF16 key back.
    """
    if config.model_type != "qwen3" or config.rope_parameters["rope_type"] != "default":
        raise ValueError("rebasing is validated only for pure Qwen3 default RoPE")
    if any(kind != "full_attention" for kind in config.layer_types):
        raise ValueError("hybrid/sliding attention is not validated")
    length = cache.get_seq_length()
    if old_positions.shape != (1, length) or new_positions.shape != (1, length):
        raise ValueError("position tensors must have shape [1, retained_length]")
    if length == 0 or (old_positions[:, 1:] - old_positions[:, :-1] != 1).any():
        raise ValueError("old positions must be contiguous")
    if (new_positions[:, 1:] - new_positions[:, :-1] != 1).any():
        raise ValueError("new positions must be contiguous")
    result = DynamicCache()
    for i, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values

        dummy = torch.empty((1, length, k.shape[-1]), device=k.device, dtype=torch.float32)
        old_cos, old_sin = rotary_embedding(dummy, old_positions.to(k.device))
        new_cos, new_sin = rotary_embedding(dummy, new_positions.to(k.device))
        cos_delta = (new_cos * old_cos + new_sin * old_sin).unsqueeze(1)
        sin_delta = (new_sin * old_cos - new_cos * old_sin).unsqueeze(1)
        old_k = k.float()
        new_k = (old_k * cos_delta + _rotate_half(old_k) * sin_delta).to(k.dtype)
        result.update(new_k, v.clone(), i)
    return result
