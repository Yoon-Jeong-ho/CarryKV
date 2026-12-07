from __future__ import annotations

import time

import attention_capture as mm
import core as rb
import natrel as nr
import selection as e1
import torch


@torch.inference_mode()
def run_pair(be, pair, cohort, ref, calibrate, base):
    natrel = cohort == "natrel"
    text = pair["memory_text"] if natrel else rb.memory_text(pair)
    ids = be.encode(text)
    k = len(ids)
    L, G = be.model.config.num_hidden_layers, be.model.config.num_key_value_heads
    qwen = isinstance(be, rb.Qwen3Backend)
    capture = e1.capture if (not natrel and be.name == "Qwen/Qwen3-4B") else mm.capture
    gates = {
        "matched_checked": 0,
        "matched_mismatch": 0,
        "carry_checked": 0,
        "carry_mismatch": 0,
        "query_checked": 0,
        "query_mismatch": 0,
        "perhead_global_cache_equal": 0,
        "perhead_global_cache_checked": 0,
        "capture_equals_frozen": 0,
        "capture_checked": 0,
        "frozen_carry_answer_equal": 0,
        "frozen_carry_answer_checked": 0,
    }
    branches = {}
    for name in ("H0", "H1"):
        row = pair[name]
        scaffold = be.scaffold(row["history_text"])
        htext = row["history_text"] if qwen else row["history_text"].rstrip()
        if be.encode(htext) != scaffold.history_ids:
            raise AssertionError("H text / H ids mismatch")
        p = len(scaffold.prefix_ids)
        hstart, hlen = len(scaffold.head_ids), len(scaffold.history_ids)
        t0 = time.monotonic()
        captured, prompt, sc = capture(be, scaffold, ids)
        start = len(scaffold.generation_ids)
        prefix = rb.forward_ids(be.model, scaffold.prefix_ids).past_key_values
        info = {
            "H_tokens": hlen,
            "P_tokens": p,
            "K": k,
            "hstart": hstart,
            "old_start": start,
            "capture_function": capture.__module__ + ".capture",
            "capture_seconds": time.monotonic() - t0,
        }
        frozen_carry = None
        if calibrate:
            frozen, fstart = be.teacher_force(scaffold, ids)
            same = bool(fstart == start and rb.equal(frozen, captured))
            gates["capture_checked"] += 1
            gates["capture_equals_frozen"] += same
            if not same:
                raise AssertionError("attention-enabled capture differs from frozen teacher_force")
            frozen_carry = rb.compose(
                prefix, be.rebase(rb.slice_cache(frozen, start, start + k), start, p)
            )
            del frozen
        carry = rb.compose(prefix, be.rebase(rb.slice_cache(captured, start, start + k), start, p))

        for arm, mask in (
            ("sink_recent", e1.sink_recent(hlen, k)),
            ("global_attn", e1.global_topk(sc["global"], k)),
        ):
            glob = mm.retained_cache(be, captured, prefix, hstart, mask, p)
            rep = torch.tensor(mask).expand(L, G, k).contiguous()
            same = rb.equal(mm.retained_cache(be, captured, prefix, hstart, rep, p), glob)
            info[f"perhead_replica_cache_equal_{arm}"] = bool(same)
            gates["perhead_global_cache_checked"] += 1
            gates["perhead_global_cache_equal"] += same
            del glob
        del sc
        qs = row["questions"]
        if natrel:
            questions = [nr.READER.format(question=q["question"]) for q in qs]
        else:
            questions = [rb.query_text(q, "R0", base) for q in qs]
        qids = [be.query_ids(x) for x in questions]

        def score(gen, q):
            return {**gen, **nr.score(gen["answer"], q)} if natrel else rb.scored(gen, q, base)

        def slim(res):
            keep = (
                "answer",
                "answer_token_ids",
                "correct",
                "canonical_answer",
                "candidates_mentioned",
                "strict",
                "format_error",
            )
            return {x: res[x] for x in keep if x in res}

        refans = ref["branches"][name]["answers"] if ref is not None else None
        if refans is not None and [x["query_id"] for x in refans] != [q["id"] for q in qs]:
            raise AssertionError("reference query order drift")
        carry_out = []
        for j, q in enumerate(qs):
            res = slim(score(be.generate(qids[j], carry), q))
            if refans is not None:
                same = res["answer_token_ids"] == refans[j]["arms"]["carry"]["answer_token_ids"]
                res["reference_parity"] = same
                gates["carry_checked"] += 1
                gates["carry_mismatch"] += not same
                if "question" in refans[j]:
                    gates["query_checked"] += 1
                    gates["query_mismatch"] += refans[j]["question"] != questions[j]
            if calibrate:
                g2 = be.generate(qids[j], frozen_carry)
                same = g2["answer_token_ids"] == res["answer_token_ids"]
                res["frozen_capture_answer_equal"] = same
                gates["frozen_carry_answer_checked"] += 1
                gates["frozen_carry_answer_equal"] += same
            carry_out.append(res)
        del carry, frozen_carry
        grid = []
        for i in range(len(qs)):
            mask = e1.topk_sorted(e1.pool(mm.query_scores(be, prompt, qids[i], hstart, hlen)), k)
            cache = mm.retained_cache(be, captured, prefix, hstart, mask, p)
            cells = []
            for j, q in enumerate(qs):
                res = slim(score(be.generate(qids[j], cache), q))
                if j == i and refans is not None:
                    same = (
                        res["answer_token_ids"]
                        == refans[j]["arms"]["snapkv_head_query"]["answer_token_ids"]
                    )
                    res["reference_parity"] = same
                    gates["matched_checked"] += 1
                    gates["matched_mismatch"] += not same
                cells.append(res)
            grid.append(cells)
            del cache, mask
        answers = [
            {
                "query_id": q["id"],
                "question": questions[j],
                "gold": q["gold"],
                "entity": q["entity"],
                "relation": q["relation"],
                "changed": q["intervention_target"],
                "fact_id": q["fact_id"],
                "carry": carry_out[j],
            }
            for j, q in enumerate(qs)
        ]
        info["branch_seconds"] = time.monotonic() - t0
        branches[name] = {"info": info, "answers": answers, "grid": grid}
        del captured, prompt, prefix
        torch.cuda.empty_cache()
    return {
        "pair_id": pair["id"],
        "memory_text": text,
        "memory_ids": ids,
        "branches": branches,
        "gates": gates,
    }
