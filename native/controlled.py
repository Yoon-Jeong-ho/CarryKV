from __future__ import annotations

import core as rb
import torch
from transformers.cache_utils import DynamicCache


def quantise(x, bits):
    """Symmetric uniform quantisation with one absmax scale per (head, position) vector."""
    levels = 2 ** (bits - 1) - 1
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    return (torch.round(xf / scale * levels) / levels * scale).to(x.dtype)


def quantised_carry(prefix, rebased, bits):
    out = DynamicCache()
    for i, (a, b) in enumerate(zip(prefix.layers, rebased.layers, strict=True)):
        out.update(
            torch.cat((a.keys, quantise(b.keys, bits)), dim=-2),
            torch.cat((a.values, quantise(b.values, bits)), dim=-2),
            i,
        )
    return out


@torch.inference_mode()
def shared_states(be, history, ids):
    """History-independent states, computed once per pair."""
    scaffold = be.scaffold(history)
    p = len(scaffold.prefix_ids)
    prefix = be.forward(scaffold.prefix_ids).past_key_values
    text = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
    return {"prefix_ids": scaffold.prefix_ids, "prefix": prefix, "text": text}


@torch.inference_mode()
def prepare(be, row, ids, arms, shared=None):
    if shared is None:
        shared = shared_states(be, row["history_text"], ids)
    scaffold = be.scaffold(row["history_text"])
    if scaffold.prefix_ids != shared["prefix_ids"]:
        raise AssertionError("fresh scaffold depends on history")
    p, n = len(scaffold.prefix_ids), len(ids)
    captured, start = be.teacher_force(scaffold, ids)
    original = rb.slice_cache(captured, start, start + n)

    full_from_capture = (
        "full" in arms
        and not isinstance(be, rb.Qwen3Backend)
        and be.full_ids(row["history_text"]) == scaffold.generation_ids
    )
    full_state = rb.slice_cache(captured, 0, start) if full_from_capture else None
    del captured
    prefix, text = shared["prefix"], shared["text"]
    rebased = be.rebase(original, start, p)
    if any(not a.values.equal(b.values) for a, b in zip(original.layers, rebased.layers, strict=True)):
        raise AssertionError("rebasing modified V")
    carry = rb.compose(prefix, rebased)
    if carry.get_seq_length() != p + n or not rb.equal(rb.slice_cache(carry, 0, p), prefix):
        raise AssertionError("fresh P / eviction geometry failed")
    states = {"text": text, "carry": carry}
    layers = len(carry.layers)
    info = {
        "H_tokens": len(scaffold.history_ids),
        "P_tokens": p,
        "S_tokens": n,
        "old_start": start,
        "prefix_token_ids": scaffold.prefix_ids,
        "memory_kv_bytes": rb.kv_bytes(carry, p),
        "layers": layers,
    }
    if "mapping_text" in arms:
        mapping = rb.mapping_text(row)
        mids = be.encode(mapping)
        states["mapping_text"] = rb.forward_ids(be.model, mids, rb.clone(prefix), p).past_key_values
        info.update(mapping_text=mapping, mapping_tokens=len(mids))
    if "full" in arms:
        full_ids = be.full_ids(row["history_text"])
        states["full"] = full_state if full_state is not None else be.forward(full_ids).past_key_values
        info["full_tokens"] = len(full_ids)
    for bits in (8,):
        if f"carry_q{bits}" in arms:
            states[f"carry_q{bits}"] = quantised_carry(prefix, rebased, bits)
    return states, info


def run_pair(be, pair, base, reader, arms, reference=None, memory=None):
    text = rb.memory_text(pair) if memory is None else memory
    ids = be.encode(text)
    if not ids or len(ids) > rb.MEMORY_CAP:
        raise ValueError("S exceeds cap; do not trim")
    branches = {}
    parity = {"checked": 0, "mismatch": 0}
    shared = shared_states(be, pair["H0"]["history_text"], ids)
    for name in ("H0", "H1"):
        row = pair[name]

        states, info = prepare(be, row, ids, arms, shared)
        answers = []
        for qi, q in enumerate(row["questions"]):
            question = rb.query_text(q, reader, base)
            qids = be.query_ids(question)
            out = {}
            for arm in arms:
                out[arm] = rb.scored(be.generate(qids, states[arm]), q, base)
            if reference is not None:
                old = reference["branches"][name]["answers"][qi]
                if old["query_id"] != q["id"]:
                    raise AssertionError("reference query drift")
                for arm in ("text", "carry", "mapping_text", "full"):
                    if arm in out:
                        parity["checked"] += 1
                        same = out[arm]["answer_token_ids"] == old["arms"][arm]["answer_token_ids"]
                        out[arm]["archived_id_parity"] = same
                        parity["mismatch"] += not same
            answers.append(
                {
                    "query_id": q["id"],
                    "question": question,
                    "gold": q["gold"],
                    "entity": q["entity"],
                    "relation": q["relation"],
                    "changed": q["intervention_target"],
                    "fact_id": q["fact_id"],
                    "arms": out,
                }
            )
        branches[name] = {"info": info, "answers": answers}
        del states
    for a, b in zip(branches["H0"]["answers"], branches["H1"]["answers"], strict=True):
        if (
            "text" in arms
            and a["arms"]["text"]["answer_token_ids"] != b["arms"]["text"]["answer_token_ids"]
        ):
            raise AssertionError("Fresh Text answers differ between histories")
    return {
        "pair_id": pair["id"],
        "reader": reader,
        "memory_text": text,
        "memory_ids": ids,
        "branches": branches,
        "archived_parity": parity,
    }
