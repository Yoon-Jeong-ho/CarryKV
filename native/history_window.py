from __future__ import annotations

import core as rb
import selection as e1
import torch

WINDOW = 32


@torch.inference_mode()
def nos_scores(be, scaffold, frozen_prompt):
    """[L, G, C] window-summed group-mean attention to candidate H positions [hstart, min(H end, n-32))."""
    model = be.model
    groups = model.config.num_key_value_heads
    ids = scaffold.generation_ids
    n = len(ids)
    hstart, hlen = len(scaffold.head_ids), len(scaffold.history_ids)
    cand_end = min(hstart + hlen, n - WINDOW)
    out = e1.attn_forward(model, ids, None, 0)
    same = rb.equal(out.past_key_values, frozen_prompt)
    scores = torch.stack(
        [
            e1.group_mean(a[:, :, n - WINDOW :, hstart:cand_end], groups).sum(dim=1)
            for a in out.attentions
        ]
    )
    del out
    torch.cuda.empty_cache()
    return scores, same, cand_end - hstart
