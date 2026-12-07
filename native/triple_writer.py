from __future__ import annotations

import core as rb
import torch
from controlled_writer import write_summary
from natrel import READER, score

WRITERS = {
    "w0": rb.INSTRUCTION,
    "triples": (
        "Create a compact memory of the preceding context for future unknown questions. "
        'Write only a list of facts, one per line, in the form "person | relation | value", and include '
        "every fact about a named person stated in the context. Do not answer any particular question. "
        "Use at most {budget} tokens.\nHistory:\n"
    ),
}


def writer_scaffold(be, history, writer):
    if writer == "w0":
        return be.scaffold(history)
    instruction = WRITERS[writer].format(budget=rb.MEMORY_CAP)
    if isinstance(be, rb.Qwen3Backend):
        return rb.Scaffold(
            be.encode("<|im_start|>user\n" + instruction),
            be.encode(rb.ASSISTANT_OPEN),
            be.encode(history),
        )

    head, tail = be._split(be._render([{"role": "user", "content": instruction + be._H}]), be._H)
    return rb.Scaffold(be.encode(head), be.encode(tail), be.encode(history.rstrip()))


@torch.inference_mode()
def run_pair(be, pair, writer):
    h0, h1 = pair["H0"], pair["H1"]
    scaffold = writer_scaffold(be, h0["history_text"], writer)
    restart = be.scaffold(h0["history_text"])
    p = len(restart.prefix_ids)
    ids, captured, start, reason = write_summary(be, scaffold)
    n = len(ids)
    original = rb.slice_cache(captured, start, start + n)
    del captured
    prefix = rb.forward_ids(be.model, restart.prefix_ids).past_key_values
    text = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
    carry = rb.compose(prefix, be.rebase(original, start, p))
    cap1, start1 = be.teacher_force(writer_scaffold(be, h1["history_text"], writer), ids)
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
