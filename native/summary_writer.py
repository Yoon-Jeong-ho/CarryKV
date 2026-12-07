from __future__ import annotations

import core as rb
import torch
from controlled_writer import write_summary
from natrel import READER, score


@torch.inference_mode()
def run_pair(be, pair):
    h0, h1 = pair["H0"], pair["H1"]
    scaffold = be.scaffold(h0["history_text"])
    p = len(scaffold.prefix_ids)
    ids, captured, start, reason = write_summary(be, scaffold)
    n = len(ids)
    original = rb.slice_cache(captured, start, start + n)
    del captured
    prefix = rb.forward_ids(be.model, scaffold.prefix_ids).past_key_values
    text = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
    carry = rb.compose(prefix, be.rebase(original, start, p))
    cap1, start1 = be.teacher_force(be.scaffold(h1["history_text"]), ids)
    carry_h1 = rb.compose(prefix, be.rebase(rb.slice_cache(cap1, start1, start1 + n), start1, p))
    del cap1
    answers = []
    for q0, q1 in zip(h0["questions"], h1["questions"], strict=True):
        question = READER.format(question=q0["question"])
        qids = be.query_ids(question)
        arms = {}
        for name, cache in (("text", text), ("carry", carry)):
            out = be.generate(qids, cache)
            arms[name] = {**out, **score(out["answer"], q0)}
        out = be.generate(qids, carry_h1)
        arms["carry_h1"] = {
            **out,
            **score(out["answer"], q1),
            "follows_H0_gold": score(out["answer"], q0)["correct"],
        }
        answers.append(
            {
                "query_id": q0["id"],
                "question": question,
                "entity": q0["entity"],
                "relation": q0["relation"],
                "changed": q0["intervention_target"],
                "gold_H0": q0["gold"],
                "gold_H1": q1["gold"],
                "candidates": q0["candidates"],
                "fact_id": q0["fact_id"],
                "arms": arms,
            }
        )
    return {
        "pair_id": pair["id"],
        "summary_text": be.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "summary_ids": ids,
        "summary_tokens": n,
        "stop_reason": reason,
        "H_tokens": len(scaffold.history_ids),
        "facts_H0": h0["facts"],
        "answers": answers,
    }
