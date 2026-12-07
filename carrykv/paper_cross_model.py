from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache

from .cache import slice_cache, summary_sha256
from .experiment import forward_ids
from .protocol_v2 import INSTRUCTION, ContextualSummary, RestartCaches, Scaffold


def _ids(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def _render(tokenizer, messages: list[dict], *, generation: bool) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)


def native_llama_scaffold(tokenizer, history: str, budget: int) -> Scaffold:
    """Derive P_head/H/P_tail from the model's actual chat template.

    Llama's template trims final user-content whitespace. The registered
    histories end in a newline; remove only that terminal whitespace and
    reject any token-boundary mismatch with native one-shot tokenization.
    """
    if not history or budget < 1:
        raise ValueError("nonempty history and positive budget required")
    h = history.rstrip()
    instruction = INSTRUCTION.format(budget=budget)
    rendered = _render(tokenizer, [{"role": "user", "content": instruction + h}], generation=True)
    if rendered.count(h) != 1:
        raise ValueError("history must occur once in native rendered prompt")
    head, tail = rendered.split(h)
    parts = (_ids(tokenizer, head), _ids(tokenizer, h), _ids(tokenizer, tail))
    if not all(parts) or sum(parts, []) != _ids(tokenizer, rendered):
        raise ValueError("native template cannot be split at H token boundary")
    expected = {
        tokenizer.convert_tokens_to_ids("<|begin_of_text|>"),
        tokenizer.convert_tokens_to_ids("<|start_header_id|>"),
        tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    }
    if None in expected or not expected.issubset(set(sum(parts, []))):
        raise ValueError("not the verified Llama 3.1 native template")
    head_ids, history_ids, tail_ids = parts
    return Scaffold(head_ids, tail_ids, history_ids)


def native_llama_query_ids(tokenizer, question: str, answer_prefix: str) -> list[int]:
    """Get the assistant-summary -> user-query -> assistant suffix from template."""
    marker = "CARRYKV_UNIQUE_SUMMARY_BOUNDARY_7b82"
    rendered = _render(
        tokenizer,
        [
            {"role": "user", "content": "memory"},
            {"role": "assistant", "content": marker},
            {"role": "user", "content": question},
        ],
        generation=True,
    )
    if rendered.count(marker) != 1:
        raise ValueError("summary boundary ambiguous in native template")
    suffix = rendered.split(marker, 1)[1]
    ids = _ids(tokenizer, suffix) + _ids(tokenizer, answer_prefix)
    if not ids or ids[0] != tokenizer.convert_tokens_to_ids("<|eot_id|>"):
        raise ValueError("native Llama query does not close summary turn")
    if _ids(tokenizer, rendered) != _ids(tokenizer, rendered.split(marker, 1)[0]) + _ids(
        tokenizer, marker
    ) + _ids(tokenizer, suffix):
        raise ValueError("native template cannot be split at S/Q boundary")
    return ids


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rebase_llama3_cache(
    cache: DynamicCache, old: torch.Tensor, new: torch.Tensor, model
) -> DynamicCache:
    """Apply native Llama RoPE R(new)R(old)^-1 to K; clone V unchanged.

    Llama 3.1 rope scaling changes frequencies, so phase is obtained from the
    model's rotary module at both absolute positions, not a Qwen theta guess.
    The denominator also handles a non-unit rotary attention scaling.
    """
    cfg = model.config
    if (
        cfg.model_type != "llama"
        or cfg.rope_parameters.get("rope_type") != "llama3"
        or len(cache.layers) != cfg.num_hidden_layers
    ):
        raise ValueError("only verified full-attention Llama 3.1 RoPE is supported")
    n = cache.get_seq_length()
    if (
        old.shape != (1, n)
        or new.shape != (1, n)
        or n < 1
        or (old[:, 1:] - old[:, :-1] != 1).any()
        or (new[:, 1:] - new[:, :-1] != 1).any()
    ):
        raise ValueError("contiguous [1, S] positions required")
    output = DynamicCache()
    rotary = model.model.rotary_emb
    for i, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values
        if not layer.is_initialized or k.shape[-2] != n or v.shape[-2] != n:
            raise ValueError(f"layer {i} has invalid retained positions")
        dummy = torch.empty((1, n, k.shape[-1]), device=k.device, dtype=torch.float32)
        oc, os = rotary(dummy, old.to(k.device))
        nc, ns = rotary(dummy, new.to(k.device))
        denom = oc.float().square() + os.float().square()
        cd = ((nc.float() * oc.float() + ns.float() * os.float()) / denom).unsqueeze(1)
        sd = ((ns.float() * oc.float() - nc.float() * os.float()) / denom).unsqueeze(1)
        new_k = (k.float() * cd + _rotate_half(k.float()) * sd).to(k.dtype)
        output.update(new_k, v.clone(), i)
    return output


@torch.inference_mode()
def capture_llama_summary(
    model, tokenizer, scaffold: Scaffold, summary_ids: list[int]
) -> ContextualSummary:
    if not summary_ids:
        raise ValueError("empty S")

    start = len(scaffold.generation_ids)
    cache = forward_ids(model, scaffold.generation_ids).past_key_values
    for token in summary_ids:
        cache = forward_ids(model, [token], cache).past_key_values
    if cache.get_seq_length() != start + len(summary_ids):
        raise AssertionError("last S token missing")
    return ContextualSummary(
        list(summary_ids),
        tokenizer.decode(summary_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        summary_sha256(summary_ids),
        cache,
        start,
        scaffold,
        "teacher_forced_serial",
    )


@torch.inference_mode()
def build_llama_restart_caches(model, summary: ContextualSummary) -> RestartCaches:
    if model.config.model_type != "llama":
        raise ValueError("not a Llama model")
    p_len, s_len = len(summary.scaffold.prefix_ids), len(summary.token_ids)

    fresh = forward_ids(model, summary.scaffold.prefix_ids + summary.token_ids).past_key_values
    prefix = slice_cache(fresh, 0, p_len)
    text = slice_cache(fresh, p_len, p_len + s_len)
    contextual = slice_cache(summary.full_cache, summary.original_start, summary.original_start + s_len)
    old = torch.arange(summary.original_start, summary.original_start + s_len).unsqueeze(0)
    compact = torch.arange(p_len, p_len + s_len).unsqueeze(0)
    rebased = rebase_llama3_cache(contextual, old, compact, model)
    direct = rebase_llama3_cache(contextual, old, torch.arange(s_len).unsqueeze(0), model)
    return RestartCaches(
        prefix,
        text,
        rebased,
        direct,
        slice_cache(summary.full_cache, 0, summary.full_cache.get_seq_length()),
        summary.scaffold,
        list(summary.token_ids),
    )
