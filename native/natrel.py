from __future__ import annotations

import re

import core as rb
import torch

ARMS = ("text", "carry", "full")

READER = "{question}\nAnswer with only the answer itself."


def score(answer, q):
    hits = [
        v
        for v in q["candidates"]
        if re.search(
            r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", answer, flags=re.IGNORECASE
        )
    ]
    return {
        "correct": hits == [q["gold"]],
        "canonical_answer": hits[0].casefold() if len(hits) == 1 else None,
        "candidates_mentioned": hits,
    }


@torch.inference_mode()
def shared_states(be, history, ids):
    """History-independent states, computed once per pair."""
    scaffold = be.scaffold(history)
    prefix = be.forward(scaffold.prefix_ids).past_key_values
    text = rb.forward_ids(be.model, ids, rb.clone(prefix), len(scaffold.prefix_ids)).past_key_values
    return {"prefix_ids": scaffold.prefix_ids, "prefix": prefix, "text": text}


@torch.inference_mode()
def prepare(be, row, ids, shared):
    scaffold = be.scaffold(row["history_text"])
    if scaffold.prefix_ids != shared["prefix_ids"]:
        raise AssertionError("fresh scaffold depends on history")
    p, n = len(scaffold.prefix_ids), len(ids)
    captured, start = be.teacher_force(scaffold, ids)
    original = rb.slice_cache(captured, start, start + n)
    full = rb.slice_cache(captured, 0, start) if not isinstance(be, rb.Qwen3Backend) else None
    del captured
    prefix, text = shared["prefix"], shared["text"]
    carry = rb.compose(prefix, be.rebase(original, start, p))
    if full is None:
        full = be.forward(be.full_ids(row["history_text"])).past_key_values
    return (
        {"text": text, "carry": carry, "full": full},
        {"H_tokens": len(scaffold.history_ids), "P_tokens": p, "S_tokens": n},
    )


def run_pair(be, pair):
    ids = be.encode(pair["memory_text"])
    branches = {}
    shared = shared_states(be, pair["H0"]["history_text"], ids)
    for name in ("H0", "H1"):
        row = pair[name]
        states, info = prepare(be, row, ids, shared)
        answers = []
        for q in row["questions"]:
            question = READER.format(question=q["question"])
            qids = be.query_ids(question)
            arms = {}
            for arm in ARMS:
                out = be.generate(qids, states[arm])
                arms[arm] = {**out, **score(out["answer"], q)}
            answers.append(
                {
                    "query_id": q["id"],
                    "question": question,
                    "gold": q["gold"],
                    "entity": q["entity"],
                    "relation": q["relation"],
                    "changed": q["intervention_target"],
                    "fact_id": q["fact_id"],
                    "arms": arms,
                }
            )
        branches[name] = {"info": info, "answers": answers}
        del states
    for a, b in zip(branches["H0"]["answers"], branches["H1"]["answers"], strict=True):
        if a["arms"]["text"]["answer_token_ids"] != b["arms"]["text"]["answer_token_ids"]:
            raise AssertionError("Fresh Text answers differ between histories")
    return {
        "pair_id": pair["id"],
        "memory_text": pair["memory_text"],
        "memory_ids": ids,
        "relations": pair["relations"],
        "branches": branches,
        "archived_parity": {"checked": 0, "mismatch": 0},
    }
