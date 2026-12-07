from __future__ import annotations

import core as rb
import torch


def writer_scaffold(be, history, writer):
    if writer not in ("w0", "w2"):
        raise ValueError("Unknown writer")
    return be.scaffold(history)


@torch.inference_mode()
def write_summary(be, scaffold, budget=rb.MEMORY_CAP):
    """Greedy query-blind generation; the last selected token is consumed into the cache."""
    out = rb.forward_ids(be.model, scaffold.generation_ids)
    cache, logits = out.past_key_values, out.logits[0, -1]
    stops = set(be.stop_ids())
    im_end = be.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != be.tokenizer.unk_token_id:
        stops.add(im_end)
    ids, reason = [], "budget"
    for _ in range(budget):
        token = int(logits.argmax().item())
        if token in stops:
            reason = "eos"
            break
        ids.append(token)
        out = rb.forward_ids(be.model, [token], cache)
        cache, logits = out.past_key_values, out.logits[0, -1]
    if not ids:
        raise RuntimeError("empty summary")
    start = len(scaffold.generation_ids)
    if cache.get_seq_length() != start + len(ids):
        raise AssertionError("summary cache is missing a token")
    return ids, cache, start, reason


def run_pair(be, pair, base, reader, reference=None, writer="w0"):
    h0, h1 = pair["H0"], pair["H1"]
    scaffold = writer_scaffold(be, h0["history_text"], writer)
    restart = be.scaffold(h0["history_text"])
    p = len(restart.prefix_ids)
    if writer == "w2":
        from carrykv.extra_memory_writer import generate_constrained_summary

        result = generate_constrained_summary(be.model, be.tokenizer, scaffold, rb.source_role_sets(h0))
        ids, captured, start, reason = (
            result.token_ids,
            result.full_cache,
            result.original_start,
            result.stop_reason,
        )
    else:
        ids, captured, start, reason = write_summary(be, scaffold)
    n = len(ids)
    original = rb.slice_cache(captured, start, start + n)
    del captured
    prefix = rb.forward_ids(be.model, restart.prefix_ids).past_key_values
    text = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
    carry = rb.compose(prefix, be.rebase(original, start, p))
    scaffold1 = writer_scaffold(be, h1["history_text"], writer)
    cap1, start1 = be.teacher_force(scaffold1, ids)
    carry_h1 = rb.compose(prefix, be.rebase(rb.slice_cache(cap1, start1, start1 + n), start1, p))
    del cap1
    summary_text = be.tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    parity = {}
    if reference is not None:
        parity["summary_ids_equal"] = reference["H0_ledger"]["token_ids"] == ids
    answers = []
    for qi, (q0, q1) in enumerate(zip(h0["questions"], h1["questions"], strict=True)):
        if q0["id"] != q1["id"] or q0["entity"] != q1["entity"]:
            raise AssertionError("paired question drift")
        question = rb.query_text(q0, reader, base)
        qids = be.query_ids(question)
        arms = {
            "text": rb.scored(be.generate(qids, text), q0, base),
            "carry": rb.scored(be.generate(qids, carry), q0, base),
        }
        h1_out = be.generate(qids, carry_h1)
        arms["carry_h1"] = {
            **rb.scored(h1_out, q1, base),
            "follows_H0_gold": rb.scored(h1_out, q0, base)["correct"],
        }
        if reference is not None:
            old = reference["branches"]["H0"]["answers"][qi]["arms"]
            for arm in ("text", "carry"):
                parity[f"{arm}_q{qi}"] = old[arm]["answer_token_ids"] == arms[arm]["answer_token_ids"]
        answers.append(
            {
                "query_id": q0["id"],
                "question": question,
                "entity": q0["entity"],
                "relation": q0["relation"],
                "changed": q0["intervention_target"],
                "gold_H0": q0["gold"],
                "gold_H1": q1["gold"],
                "fact_id": q0["fact_id"],
                "arms": arms,
            }
        )
    return {
        "pair_id": pair["id"],
        "reader": reader,
        "summary_text": summary_text,
        "summary_ids": ids,
        "summary_tokens": n,
        "stop_reason": reason,
        "H_tokens": len(scaffold.history_ids),
        "facts_H0": h0["facts"],
        "facts_H1": h1["facts"],
        "answers": answers,
        "archived_parity": parity,
    }
