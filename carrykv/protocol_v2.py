from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache

from .cache import rebase_qwen3_cache, slice_cache, summary_sha256
from .experiment import forward_ids

INSTRUCTION = (
    "Create a compact memory of the preceding context for future unknown questions. "
    "Preserve identifiers, values, entities, relationships, state changes, and chronology. "
    "Do not answer any particular question. Use at most {budget} tokens.\nHistory:\n"
)

ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _ids(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class Scaffold:
    head_ids: list[int]
    tail_ids: list[int]
    history_ids: list[int]

    @property
    def prefix_ids(self) -> list[int]:
        return self.head_ids + self.tail_ids

    @property
    def generation_ids(self) -> list[int]:
        return self.head_ids + self.history_ids + self.tail_ids


def make_scaffold(tokenizer, history: str, budget: int = 256) -> Scaffold:
    """Create exact P_head+H+P_tail IDs without consulting a question."""
    if budget < 1:
        raise ValueError("summary budget must be positive")
    head = _ids(tokenizer, "<|im_start|>user\n" + INSTRUCTION.format(budget=budget))
    history_ids = _ids(tokenizer, history)
    tail = _ids(tokenizer, ASSISTANT_OPEN)
    if not history_ids:
        raise ValueError("history must not be empty")
    return Scaffold(head, tail, history_ids)


def make_query_ids(tokenizer, question: str, answer_prefix: str = "") -> list[int]:
    """Fixed post-summary Q, including role boundaries and answer prefix."""
    return (
        _ids(tokenizer, "<|im_end|>\n<|im_start|>user\n")
        + _ids(tokenizer, question)
        + _ids(tokenizer, ASSISTANT_OPEN)
        + _ids(tokenizer, answer_prefix)
    )


@dataclass
class ContextualSummary:
    token_ids: list[int]
    text: str
    sha256: str
    full_cache: DynamicCache
    original_start: int
    scaffold: Scaffold
    stop_reason: str


@torch.inference_mode()
def generate_contextual_summary(
    model, tokenizer, scaffold: Scaffold, budget: int = 256
) -> ContextualSummary:
    """Generate S and *consume the last selected S token* into the full cache."""
    if budget < 1:
        raise ValueError("summary budget must be positive")
    output = forward_ids(model, scaffold.generation_ids)
    cache = output.past_key_values
    logits = output.logits[0, -1]
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    generated: list[int] = []
    reason = "budget"
    for _ in range(budget):
        token = int(logits.argmax().item())
        if token in stop_ids:
            reason = "eos"
            break
        generated.append(token)
        output = forward_ids(model, [token], cache)
        cache, logits = output.past_key_values, output.logits[0, -1]
    if not generated:
        raise RuntimeError("model produced an empty summary")
    start = len(scaffold.generation_ids)
    if cache.get_seq_length() != start + len(generated):
        raise AssertionError("summary cache is missing a selected token")
    return ContextualSummary(
        generated,
        tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        summary_sha256(generated),
        cache,
        start,
        scaffold,
        reason,
    )


@torch.inference_mode()
def teacher_force_contextual_summary(
    model, tokenizer, scaffold: Scaffold, token_ids: list[int]
) -> ContextualSummary:
    """Capture every exact S token under a supplied H without regenerating S.

    This uses the same per-token cache-update path as greedy summary generation;
    the caller must separately prove S was selected without the future query.
    """
    if not token_ids or not all(isinstance(token, int) and token >= 0 for token in token_ids):
        raise ValueError("nonempty integer summary-token IDs required")
    prompt = forward_ids(model, scaffold.generation_ids)
    cache = prompt.past_key_values
    start = len(scaffold.generation_ids)
    for token in token_ids:
        cache = forward_ids(model, [token], cache).past_key_values
    if cache.get_seq_length() != start + len(token_ids):
        raise AssertionError("teacher-forced summary cache is missing a token")
    ids = list(token_ids)
    return ContextualSummary(
        ids,
        tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        summary_sha256(ids),
        cache,
        start,
        scaffold,
        "teacher_forced",
    )


def _clone(cache: DynamicCache) -> DynamicCache:
    return slice_cache(cache, 0, cache.get_seq_length())


@dataclass
class RestartCaches:
    """Unmodified sources; call compose() for each independent continuation."""

    prefix: DynamicCache
    text_summary: DynamicCache
    contextual_summary: DynamicCache
    direct_summary: DynamicCache
    full_context: DynamicCache
    scaffold: Scaffold
    summary_ids: list[int]

    @property
    def query_position(self) -> int:
        return self.prefix.get_seq_length() + len(self.summary_ids)

    def compose(
        self,
        key_source: str = "text",
        value_source: str = "text",
        contextual_value_layers: range | None = None,
    ) -> DynamicCache:
        """Compose a compact prefix. Sources are 'text' or 'context'.

        If contextual_value_layers is provided, selected layers use V_context
        and all other layers V_text; K follows key_source. This overrides
        value_source and deliberately does not alter the fresh P segment.
        """
        if key_source not in ("text", "context") or value_source not in ("text", "context"):
            raise ValueError("unknown cache source")
        n = len(self.text_summary.layers)
        if contextual_value_layers is not None and any(
            i < 0 or i >= n for i in contextual_value_layers
        ):
            raise ValueError("contextual layer index outside model")
        selected = set(contextual_value_layers) if contextual_value_layers is not None else None
        result = DynamicCache()
        for i in range(n):
            p = self.prefix.layers[i]
            t = self.text_summary.layers[i]
            c = self.contextual_summary.layers[i]
            if t.keys.shape != c.keys.shape or t.values.shape != c.values.shape:
                raise ValueError(f"summary shape mismatch at layer {i}")
            key = (t if key_source == "text" else c).keys
            use_context_v = (i in selected) if selected is not None else value_source == "context"
            value = (c if use_context_v else t).values
            result.update(torch.cat((p.keys, key), dim=-2), torch.cat((p.values, value), dim=-2), i)
        return result

    def direct(self) -> DynamicCache:
        return _clone(self.direct_summary)

    def full(self) -> DynamicCache:
        return _clone(self.full_context)


@torch.inference_mode()
def build_restart_caches(model, summary: ContextualSummary) -> RestartCaches:
    """Make fresh P and S, contextual S rebased to |P|, and full reference."""
    if model.config.model_type != "qwen3" or any(
        t != "full_attention" for t in model.config.layer_types
    ):
        raise ValueError("v2 supports pure full-attention Qwen3 only")
    p = forward_ids(model, summary.scaffold.prefix_ids).past_key_values
    p_len = p.get_seq_length()
    fresh_ps = forward_ids(model, summary.token_ids, p).past_key_values

    prefix = slice_cache(fresh_ps, 0, p_len)
    text_s = slice_cache(fresh_ps, p_len, p_len + len(summary.token_ids))
    contextual_s = slice_cache(
        summary.full_cache, summary.original_start, summary.original_start + len(summary.token_ids)
    )
    old = torch.arange(
        summary.original_start, summary.original_start + len(summary.token_ids)
    ).unsqueeze(0)
    target = torch.arange(p_len, p_len + len(summary.token_ids)).unsqueeze(0)
    rebased = rebase_qwen3_cache(contextual_s, old, target, model.model.rotary_emb, model.config)
    direct = rebase_qwen3_cache(
        contextual_s,
        old,
        torch.arange(len(summary.token_ids)).unsqueeze(0),
        model.model.rotary_emb,
        model.config,
    )
    return RestartCaches(
        prefix,
        text_s,
        rebased,
        direct,
        _clone(summary.full_cache),
        summary.scaffold,
        list(summary.token_ids),
    )
