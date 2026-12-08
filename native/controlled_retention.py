"""Query-independent head-wise selection for the controlled inventories in Table 16A."""
import torch

import attention_capture as capture
import core as rb
import history_window
import selection


def h2o_select(scores, budget):
    """Reserve floor(K/2) recent slots, then rank the older positions per KV head."""
    length = scores.size(-1)
    if not 0 < budget <= length:
        raise ValueError("Invalid H2O budget")
    split = length - budget // 2
    heavy = selection.topk_sorted(scores[..., :split], budget - budget // 2)
    recent = torch.arange(split, length, device=scores.device).expand(*scores.shape[:-1], -1)
    return torch.cat((heavy, recent), dim=-1)


@torch.inference_mode()
def run_pair(be, pair, base):
    ids = be.encode(rb.memory_text(pair))
    k = len(ids)
    branches = {}
    for h in ("H0", "H1"):
        row = pair[h]
        scaffold = be.scaffold(row["history_text"])
        start, offset = len(scaffold.generation_ids), len(scaffold.head_ids)
        p = len(scaffold.prefix_ids)
        if be.name == "Qwen/Qwen3-4B":
            cache, prompt, scores = selection.capture(be, scaffold, ids, h2o=True)
        else:
            cache, prompt, scores = capture.capture(be, scaffold, ids)
        raw, same, candidates = history_window.nos_scores(be, scaffold, prompt)
        if not same or candidates < k:
            raise ValueError("Standard SnapKV prompt parity or budget failed")
        masks = {
            "snapkv_head_noS": selection.topk_sorted(selection.pool(raw), k),
            "snapkv_head": selection.topk_sorted(selection.pool(scores["snap_raw"]), k),
            "snapkv_head_fullS": selection.topk_sorted(selection.pool(scores["snap_full"]), k),
        }
        if "h2o_acc" in scores:
            masks["h2o_head"] = h2o_select(scores["h2o_acc"], k)
        prefix = rb.forward_ids(be.model, scaffold.prefix_ids).past_key_values
        states = {key: capture.retained_cache(be, cache, prefix, offset, mask, p)
                  for key, mask in masks.items()}
        states["carry"] = rb.compose(prefix, be.rebase(rb.slice_cache(cache, start, start+k), start, p))
        answers = []
        for q in row["questions"]:
            qids = be.query_ids(rb.query_text(q, "R0", base))
            arms = {key: rb.scored(be.generate(qids, state), q, base)
                    for key, state in states.items()}
            answers.append(dict(query_id=q["id"], gold=q["gold"],
                                changed=q["intervention_target"], arms=arms))
        branches[h] = {"answers": answers, "budget": k}
        del states, cache, prompt, prefix, raw, masks, scores
    return {"pair_id": pair["id"], "branches": branches}
