from __future__ import annotations

import sys
import time

import attention_capture as mm
import core as rb
import history_window as nos
import natrel as nr
import selection as e1
import torch

GLOBAL = ("sink_recent", "global_attn")


@torch.inference_mode()
def gqa_check(be, ids):
    """Recompute layer 0 / L-1 attention probabilities from the layer's own projections for every
    (query head, KV head) pair; query head h must be reproduced by KV head h // n_rep and best by it."""
    model = be.model
    c = model.config
    n_rep = c.num_attention_heads // c.num_key_value_heads
    layers = sorted({0, c.num_hidden_layers - 1})
    seen, hooks = {}, []
    for li in layers:
        attn = model.model.layers[li].self_attn

        def pre(mod, args, kwargs, li=li):
            seen[li] = (
                kwargs["hidden_states"] if "hidden_states" in kwargs else args[0],
                kwargs["position_embeddings"],
            )

        hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        out = e1.attn_forward(model, ids, None, 0)
    finally:
        for h in hooks:
            h.remove()
    report = {"n_rep": n_rep, "layers": {}}
    for li in layers:
        attn = model.model.layers[li].self_attn
        apply_rope = sys.modules[type(attn).__module__].apply_rotary_pos_emb
        x, (cos, sin) = seen[li]
        shape = (*x.shape[:-1], -1, attn.head_dim)
        q, k = attn.q_proj(x).view(shape), attn.k_proj(x).view(shape)
        if hasattr(attn, "q_norm"):
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        s = q.shape[2]
        causal = torch.full((s, s), float("-inf"), device=q.device, dtype=q.dtype).triu(1)
        ref = out.attentions[li][0]
        err = torch.empty(q.shape[1], k.shape[1])
        for g in range(k.shape[1]):
            w = torch.matmul(q[0], k[0, g].transpose(0, 1).unsqueeze(0)) * attn.scaling + causal
            w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            err[:, g] = (w.float() - ref.float()).abs().amax(dim=(-1, -2)).cpu()
        expected = torch.arange(q.shape[1]) // n_rep
        own = err[torch.arange(q.shape[1]), expected]
        other = err.clone()
        other[torch.arange(q.shape[1]), expected] = float("inf")
        ok = bool((err.argmin(dim=1) == expected).all() and (own < other.amin(dim=1)).all())
        report["layers"][li] = {
            "ok": ok,
            "max_err_own_kv_head": own.max().item(),
            "min_err_other_kv_heads": other.amin().item(),
        }
    report["ok"] = all(v["ok"] for v in report["layers"].values())
    if not report["ok"]:
        raise AssertionError(f"GQA mapping check failed: {report}")
    return report


@torch.inference_mode()
def run_pair(be, pair, arms, ref, calibrate):
    ids = be.encode(pair["memory_text"])
    k = len(ids)
    L, G = be.model.config.num_hidden_layers, be.model.config.num_key_value_heads
    qwen = isinstance(be, rb.Qwen3Backend)
    branches = {}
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
        "a6_boundary_rule": 0,
    }
    prev_text = None
    for name in ("H0", "H1"):
        row = pair[name]
        scaffold = be.scaffold(row["history_text"])
        htext = row["history_text"] if qwen else row["history_text"].rstrip()
        if be.encode(htext) != scaffold.history_ids:
            raise AssertionError("H text / H ids mismatch")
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
        frozen_carry = None
        prefix = rb.forward_ids(be.model, scaffold.prefix_ids).past_key_values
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
        states, masks = {}, {}
        original = rb.slice_cache(captured, start, start + k)
        states["text"] = rb.forward_ids(be.model, ids, rb.clone(prefix), p).past_key_values
        states["carry"] = rb.compose(prefix, be.rebase(original, start, p))
        del original
        if "snapkv_head_noS" in arms:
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
        masks["global_attn"] = e1.global_topk(sc["global"], k)
        masks["snapkv_head"] = e1.topk_sorted(e1.pool(sc["snap_raw"]), k)
        masks["snapkv_head_fullS"] = e1.topk_sorted(e1.pool(sc["snap_full"]), k)
        for arm in masks:
            states[arm] = mm.retained_cache(be, captured, prefix, hstart, masks[arm], p)
        for arm in GLOBAL:
            rep = torch.tensor(masks[arm]).expand(L, G, k).contiguous()
            rcache = mm.retained_cache(be, captured, prefix, hstart, rep, p)
            same = rb.equal(rcache, states[arm])
            info[f"perhead_replica_cache_equal_{arm}"] = bool(same)
            gates["perhead_global_cache_checked"] += 1
            gates["perhead_global_cache_equal"] += same
            if calibrate:
                states[arm + "_perhead_replica"] = rcache
            del rcache
        if prev_text is not None and not rb.equal(prev_text, states["text"]):
            raise AssertionError("Fresh Text cache depends on history")
        prev_text = states["text"]
        struct = mm.h_structure(be.tokenizer, row, htext, scaffold.history_ids)
        shape = (L, G, hlen)
        static_masks = {a: e1.to_mask(masks[a], shape, be.device) for a in masks}
        refans = (
            {x["query_id"]: x for x in ref["branches"][name]["answers"]} if ref is not None else None
        )
        answers = []
        for q in row["questions"]:
            question = nr.READER.format(question=q["question"])
            qids = be.query_ids(question)
            fact = struct["facts"][q["fact_id"]]
            local, extra = {}, {}
            if "snapkv_head_query" in arms:
                local["snapkv_head_query"] = e1.topk_sorted(
                    e1.pool(mm.query_scores(be, prompt, qids, hstart, hlen)), k
                )
            out = {}
            for arm in arms:
                if arm in local:
                    cache = mm.retained_cache(be, captured, prefix, hstart, local[arm], p)
                    m = e1.to_mask(local[arm], shape, be.device)
                else:
                    cache = states[arm]
                    m = static_masks.get(arm)
                gen = be.generate(qids, cache)
                res = {**gen, **nr.score(gen["answer"], q)}
                if m is not None:
                    res["coverage"] = e1.coverage(m, fact)
                res.update(extra.get(arm, {}))
                out[arm] = res
            if calibrate:
                gen = be.generate(qids, frozen_carry)
                same = gen["answer_token_ids"] == out["carry"]["answer_token_ids"]
                out["carry"]["frozen_capture_answer_equal"] = same
                gates["frozen_carry_answer_checked"] += 1
                gates["frozen_carry_answer_equal"] += same
                for arm in GLOBAL:
                    if arm not in out:
                        continue
                    r2 = be.generate(qids, states[arm + "_perhead_replica"])
                    same = r2["answer_token_ids"] == out[arm]["answer_token_ids"]
                    out[arm]["perhead_replica_answer_equal"] = same
                    gates["perhead_replica_answer_checked"] += 1
                    gates["perhead_replica_answer_equal"] += same
            if refans is not None:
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
        info["global_masks"] = {a: masks[a] for a in GLOBAL}
        info["fact_sentence_found"] = {
            f: bool(v["sentence_tokens"]) for f, v in struct["facts"].items()
        }
        info["branch_seconds"] = time.monotonic() - t0
        branches[name] = {"info": info, "answers": answers}
        del states, captured, prompt, static_masks, masks, sc, frozen_carry
        torch.cuda.empty_cache()
    for a, b in zip(branches["H0"]["answers"], branches["H1"]["answers"], strict=True):
        if a["arms"]["text"]["answer_token_ids"] != b["arms"]["text"]["answer_token_ids"]:
            raise AssertionError("Fresh Text answers differ between histories")
    return {
        "pair_id": pair["id"],
        "memory_text": pair["memory_text"],
        "memory_ids": ids,
        "relations": pair["relations"],
        "branches": branches,
        "gates": gates,
    }
