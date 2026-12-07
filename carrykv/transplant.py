from __future__ import annotations

from transformers.cache_utils import DynamicCache


def clone_cache(cache):
    """Full slices may be contiguous aliases: explicitly own every K/V tensor."""
    result = DynamicCache()
    for index, layer in enumerate(cache.layers):
        result.update(layer.keys.clone(), layer.values.clone(), index)
    return result


def patch_summary(receiver, donor, p_len, s_len, indices, component="kv", layers=None):
    expected = p_len + s_len
    layer_ids = list(range(len(receiver.layers))) if layers is None else list(layers)
    if (
        component not in {"k", "v", "kv"}
        or p_len <= 0
        or s_len <= 0
        or receiver.get_seq_length() != expected
        or donor.get_seq_length() != expected
        or len(receiver.layers) != len(donor.layers)
        or not indices
        or len(indices) != len(set(indices))
        or any(i < 0 or i >= s_len for i in indices)
        or not layer_ids
        or len(layer_ids) != len(set(layer_ids))
        or any(i < 0 or i >= len(receiver.layers) for i in layer_ids)
    ):
        raise ValueError("invalid compact component/layer patch boundary")
    patched = clone_cache(receiver)
    positions = [p_len + i for i in indices]
    for index, (r, d, out) in enumerate(
        zip(receiver.layers, donor.layers, patched.layers, strict=True)
    ):
        for attr in ("keys", "values"):
            original, other, target = getattr(r, attr), getattr(d, attr), getattr(out, attr)
            if original.shape != other.shape or original.shape[-2] != expected:
                raise ValueError("patch shape mismatch")
            if not original[..., :p_len, :].equal(other[..., :p_len, :]):
                raise ValueError("donor/receiver fresh P differ")
            if index in layer_ids and (
                (attr == "keys" and "k" in component) or (attr == "values" and "v" in component)
            ):
                target[..., positions, :] = other[..., positions, :]
            if not target[..., :p_len, :].equal(original[..., :p_len, :]):
                raise AssertionError("patch modified P")
    return patched
