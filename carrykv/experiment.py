from __future__ import annotations

import time

import torch
from transformers.cache_utils import DynamicCache


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak(device: torch.device) -> int | None:
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def forward_ids(
    model, ids: list[int], cache: DynamicCache | None = None, position_start: int | None = None
):
    """Consume exact IDs, with physical-mask length decoupled from RoPE positions."""
    if not ids:
        raise ValueError("cannot forward empty token sequence")
    device = next(model.parameters()).device
    past = cache.get_seq_length() if cache is not None else 0
    position_start = past if position_start is None else position_start
    input_ids = torch.tensor([ids], device=device, dtype=torch.long)
    position_ids = torch.arange(position_start, position_start + len(ids), device=device).unsqueeze(0)
    attention_mask = torch.ones((1, past + len(ids)), device=device, dtype=torch.long)
    return model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )


@torch.inference_mode()
def answer_with_cache(
    model,
    tokenizer,
    query_ids: list[int],
    prefix_cache: DynamicCache,
    position_start: int,
    max_new_tokens: int = 32,
) -> dict:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    start = time.perf_counter()
    out = forward_ids(model, query_ids, prefix_cache, position_start)
    _sync(device)
    first_token_seconds = time.perf_counter() - start
    logits = out.logits[0, -1]
    cache = out.past_key_values
    generated = []
    next_position = position_start + len(query_ids)
    for _ in range(max_new_tokens):
        token = int(logits.argmax().item())
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        if len(generated) == max_new_tokens:
            break
        out = forward_ids(model, [token], cache, next_position)
        logits = out.logits[0, -1]
        cache = out.past_key_values
        next_position += 1
    _sync(device)
    elapsed = time.perf_counter() - start
    return {
        "answer": tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
        "answer_token_ids": generated,
        "first_token_seconds": first_token_seconds,
        "generation_seconds": elapsed,
        "peak_gpu_bytes": _peak(device),
    }
