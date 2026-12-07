from __future__ import annotations

import time

import attention_capture as mm
import core as rb
import history_window as nos
import natrel as nr
import selection as e1
import torch

ARMS = ("text", "carry", "snapkv_head", "snapkv_head_fullS", "snapkv_head_noS", "sink_recent")


@torch.inference_mode()
def run_pair(be, pair, ref, calibrate):
    ids = list(ref["summary_ids"])
    k = len(ids)
    if k != ref["summary_tokens"]:
        raise AssertionError("summary length")
    L, G = be.model.config.num_hidden_layers, be.model.config.num_key_value_heads
    qwen = isinstance(be, rb.Qwen3Backend)
    gates = {
        "text_carry_checked": 0,
        "text_carry_mismatch": 0,
        "question_checked": 0,
        "question_mismatch": 0,
        "perhead_global_cache_equal": 0,
        "perhead_global_cache_checked": 0,
        "capture_equals_frozen": 0,
        "capture_checked": 0,
        "frozen_carry_answer_equal": 0,
        "frozen_carry_answer_checked": 0,
        "perhead_replica_answer_equal": 0,
        "perhead_replica_answer_checked": 0,
        "nos_prompt_attn_cache_equal": 0,
        "nos_prompt_attn_cache_checked": 0,
    }
    row = pair["H0"]
    scaffold = be.scaffold(row["history_text"])
    htext = row["history_text"] if qwen else row["history_text"].rstrip()
    if be.encode(htext) != scaffold.history_ids:
        raise AssertionError("H text / H ids mismatch")
    if len(scaffold.history_ids) != ref["H_tokens"]:
        raise AssertionError("H length differs from the natsum record")
    p = len(scaffold.prefix_ids)
    hstart, hlen = len(scaffold.head_ids), len(scaffold.history_ids)
    t0 = time.monotonic()
    captured, prompt, sc = mm.capture(be, scaffold, ids)
    start = len(scaffold.generation_ids)
    info = {
        "H_tokens": hlen,
        "P_tokens": p,
        "K": k,
        "hstart": hstart,
        "old_start": start,
        "capture_seconds": time.monotonic() - t0,
    }
    prefix = rb.forward_ids(be.model, scaffold.prefix_ids).past_key_values
    frozen_carry = None
    if calibrate:
        frozen, fstart = be.teacher_force(scaffold, ids)
        same = bool(fstart == start and rb.equal(frozen, captured))
        gates["capture_checked"] += 1
        gates["capture_equals_frozen"] += same
        if not same:
            raise AssertionError("attention-enabled capture differs from frozen teacher_force")
        frozen_carry = rb.compose(prefix, be.rebase(rb.slice_cache(frozen, start, start + k), start, p))
        del frozen
    states, masks = {}, {}
    original = rb.slice_cache(captured, start, start + k)
    states["text"] = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
    states["carry"] = rb.compose(prefix, be.rebase(original, start, p))
    del original
    raw, same, ncand = nos.nos_scores(be, scaffold, prompt)
    gates["nos_prompt_attn_cache_checked"] += 1
    gates["nos_prompt_attn_cache_equal"] += same
    if not same:
        raise AssertionError("attention-enabled prompt forward differs from frozen forward")
    if ncand < k:
        raise AssertionError("fewer history candidates than K")
    info["nos_candidates"] = ncand
    masks["snapkv_head_noS"] = e1.topk_sorted(e1.pool(raw), k)
    del raw
    masks["sink_recent"] = e1.sink_recent(hlen, k)
    masks["snapkv_head"] = e1.topk_sorted(e1.pool(sc["snap_raw"]), k)
    masks["snapkv_head_fullS"] = e1.topk_sorted(e1.pool(sc["snap_full"]), k)
    info["snap_window_tokens"] = min(e1.SNAP_WINDOW, k)
    for arm in masks:
        states[arm] = mm.retained_cache(be, captured, prefix, hstart, masks[arm], p)

    rep = torch.tensor(masks["sink_recent"]).expand(L, G, k).contiguous()
    rcache = mm.retained_cache(be, captured, prefix, hstart, rep, p)
    same = rb.equal(rcache, states["sink_recent"])
    info["perhead_replica_cache_equal_sink_recent"] = bool(same)
    gates["perhead_global_cache_checked"] += 1
    gates["perhead_global_cache_equal"] += same
    if not same:
        raise AssertionError("per-head path with replicated global mask differs from the global path")
    replica = rcache if calibrate else None
    del rcache
    struct = mm.h_structure(be.tokenizer, row, htext, scaffold.history_ids)
    shape = (L, G, hlen)
    static_masks = {a: e1.to_mask(masks[a], shape, be.device) for a in masks}
    refans = {x["query_id"]: x for x in ref["answers"]}
    if len(refans) != len(row["questions"]):
        raise AssertionError("question count differs from the natsum record")
    answers = []
    for q in row["questions"]:
        question = nr.READER.format(question=q["question"])
        qids = be.query_ids(question)
        fact = struct["facts"][q["fact_id"]]
        out = {}
        for arm in ARMS:
            cache = states[arm]
            m = static_masks.get(arm)
            gen = be.generate(qids, cache)
            res = {**gen, **nr.score(gen["answer"], q)}
            if m is not None:
                res["coverage"] = e1.coverage(m, fact)
            out[arm] = res
        if calibrate:
            gen = be.generate(qids, frozen_carry)
            same = gen["answer_token_ids"] == out["carry"]["answer_token_ids"]
            out["carry"]["frozen_capture_answer_equal"] = same
            gates["frozen_carry_answer_checked"] += 1
            gates["frozen_carry_answer_equal"] += same
            r2 = be.generate(qids, replica)
            same = r2["answer_token_ids"] == out["sink_recent"]["answer_token_ids"]
            out["sink_recent"]["perhead_replica_answer_equal"] = same
            gates["perhead_replica_answer_checked"] += 1
            gates["perhead_replica_answer_equal"] += same
        old = refans[q["id"]]
        gates["question_checked"] += 1
        gates["question_mismatch"] += old["question"] != question
        for arm in ("text", "carry"):
            gates["text_carry_checked"] += 1
            same = out[arm]["answer_token_ids"] == old["arms"][arm]["answer_token_ids"]
            out[arm]["reference_id_parity"] = same
            gates["text_carry_mismatch"] += not same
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
    info["sink_recent_mask"] = masks["sink_recent"]
    info["fact_sentence_found"] = {f: bool(v["sentence_tokens"]) for f, v in struct["facts"].items()}
    info["branch_seconds"] = time.monotonic() - t0
    del states, captured, prompt, static_masks, masks, sc, frozen_carry, replica
    torch.cuda.empty_cache()
    return {
        "pair_id": pair["id"],
        "summary_ids": ids,
        "summary_text": ref["summary_text"],
        "summary_tokens": k,
        "info": info,
        "answers": answers,
        "gates": gates,
    }
