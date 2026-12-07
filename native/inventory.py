"""Numeric-code inventories, fixed-memory placement, and donor interventions."""

from dataclasses import replace

from carrykv import paper_cross_model as llama
from carrykv import protocol_v2 as qwen
from carrykv.cache import slice_cache
from carrykv.experiment import answer_with_cache
from carrykv.native_qa import parse_free_answer
from carrykv.transplant import patch_summary

NEUTRAL = (
    "Read the following passage. Your next text is supplied externally. Process the passage normally and "
    "continue with that supplied text. Do not answer a future question. Use at most {budget} tokens. "
    "Review every record as text.\nHistory:\n"
)


def build(be, history, ids, budget, use_llama, neutral):
    if use_llama:
        sc = llama.native_llama_scaffold(be.tokenizer, history, budget)
        ctx = llama.capture_llama_summary(be.model, be.tokenizer, sc, ids)
        return sc, llama.build_llama_restart_caches(be.model, ctx)
    sc = qwen.make_scaffold(be.tokenizer, history, budget)
    writer = sc
    if neutral:
        writer = replace(sc, head_ids=be.encode("<|im_start|>user\n" + NEUTRAL.format(budget=budget)))
        if len(writer.head_ids) != len(sc.head_ids):
            raise ValueError("Neutral instruction changed memory positions")
    ctx = qwen.teacher_force_contextual_summary(be.model, be.tokenizer, writer, ids)
    return sc, qwen.build_restart_caches(be.model, replace(ctx, scaffold=sc))


def interventions(payload, task, layers, use_llama):
    if use_llama:
        masks = payload["semantic_selection"]["masks"]
        value = masks["swapped_values"]
        specs = {key: (mask, "kv", None) for key, mask in masks.items()}
        tag = "swapped_values"
    else:
        value = payload["regions"]["value"]
        specs = {
            "value": (value, "kv", None),
            "value_random": (payload["random_controls"]["value"], "kv", None),
        }
        if task == "entity-control":
            specs["entity"] = (payload["regions"]["entity"], "kv", None)
            specs["entity_random"] = (payload["random_controls"]["entity"], "kv", None)
            return specs
        tag = "value"
    for component in ("k", "v"):
        specs[tag + "_" + component + "_only"] = (value, component, None)
    for first in range(0, layers, 4):
        for component in ("kv",) if use_llama else ("kv", "k"):
            specs[f"{tag}_{component}_layers_{first:02}_{first + 3:02}"] = (
                value,
                component,
                range(first, first + 4),
            )
    return specs


def evaluate(be, row, task, model):
    use_llama = model == "llama8"
    transplant = task in ("transplant", "entity-control")
    budget = 64 if (transplant and not use_llama) or task == "neutral" else 256
    query = llama.native_llama_query_ids if use_llama else qwen.make_query_ids
    answer_prefix = row.get("answer_prefix", " Answer:")
    output = {"pair_id": row["pair_id"], "conditions": {}}
    if task == "placement":
        conditions = row["renderings"]
    elif transplant and use_llama:
        conditions = row["formats"]
    else:
        conditions = {"standard": {}}
    for name, fields in conditions.items():
        payload = {**row, **fields}
        ids = be.encode(payload["summary_text"])
        if ids != payload.get("summary_token_ids", ids) or not 0 < len(ids) <= budget:
            raise ValueError("Memory IDs or budget changed")
        prefix = None
        caches = []
        for h in ("h0", "h1"):
            sc, restart = build(be, payload[h + "_text"], ids, budget, use_llama, task == "neutral")
            if caches and sc.prefix_ids != prefix:
                raise ValueError("Prefix differs between histories")
            prefix = sc.prefix_ids
            caches.append(
                {
                    "text": restart.compose("text", "text"),
                    "carry": restart.compose("context", "context"),
                }
            )
        results = []
        for i, h in enumerate(("h0", "h1")):
            receiver = caches[i]["carry"]
            donor = caches[1 - i]["carry"]
            specs = interventions(payload, task, len(receiver.layers), use_llama) if transplant else {}
            for q in row["queries"]:
                entity = q["entity"]
                target = row[h + "_mapping"][entity]
                other = row[f"h{1 - i}_mapping"][entity]
                qids = query(be.tokenizer, q["question"], answer_prefix)
                arms = {}
                for arm in ["receiver", *specs] if transplant else ["text", "carry"]:
                    if arm in specs:
                        positions, component, layers = specs[arm]
                        cache = patch_summary(
                            receiver, donor, len(prefix), len(ids), positions, component, layers
                        )
                    else:
                        cache = receiver if arm == "receiver" else caches[i][arm]
                    n = cache.get_seq_length()
                    if n != len(prefix) + len(ids):
                        raise ValueError("Source KV remains in restart")
                    ans = answer_with_cache(
                        be.model, be.tokenizer, qids, slice_cache(cache, 0, n), n, 8
                    )
                    parsed = parse_free_answer(ans["answer"])
                    arms[arm] = {
                        "answer": ans["answer"],
                        "correct": parsed == target,
                        "exact_donor": parsed == other,
                    }
                results.append(
                    dict(history=h, entity=entity, gold=target, changed=target != other, arms=arms)
                )
        output["conditions"][name] = results
    return output
