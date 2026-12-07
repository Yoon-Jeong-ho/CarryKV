from __future__ import annotations

import re

import core as rb
import selection as e1
import torch
from transformers.cache_utils import DynamicCache

SNAP_WINDOW = e1.SNAP_WINDOW


def rebase_template(cache, old, new, rotary):
    """core.rotate_keys per layer.  old: [K] (global) or [L, G, K] (head-specific); new: [K]."""
    result = DynamicCache()
    for i, layer in enumerate(cache.layers):
        o = old[i] if old.ndim == 3 else old
        result.update(rb.rotate_keys(layer.keys, o, new, rotary), layer.values.clone(), i)
    return result


def retained_cache(be, captured, prefix, hstart, relative, p):
    """relative: list (global) or LongTensor [L, G, K] (head-specific) of H-relative positions."""
    qwen = isinstance(be, rb.Qwen3Backend)
    if isinstance(relative, list):
        k = len(relative)
        if relative != sorted(set(relative)):
            raise AssertionError("global mask must be distinct/sorted")
        absolute = [hstart + i for i in relative]
        sel = e1.gather_global(captured, absolute)
        old = torch.tensor([absolute]) if qwen else torch.tensor(absolute)
    else:
        k = relative.shape[-1]
        if not (relative[..., 1:] > relative[..., :-1]).all():
            raise AssertionError("head masks must be distinct/sorted")
        old = relative.cpu() + hstart
        sel = e1.gather_heads(captured, old)
    if qwen:
        reb = e1.rebase_heads(sel, old, torch.arange(p, p + k).unsqueeze(0), be.rotary())
    else:
        reb = rebase_template(sel, old, torch.arange(p, p + k), be.rotary())
    if any(not a.values.equal(b.values) for a, b in zip(sel.layers, reb.layers, strict=True)):
        raise AssertionError("V modified")
    cache = rb.compose(prefix, reb)
    if cache.get_seq_length() != p + k or not rb.equal(rb.slice_cache(cache, 0, p), prefix):
        raise AssertionError("fresh P / budget geometry failed")
    return cache


@torch.inference_mode()
def capture(be, scaffold, ids):
    model = be.model
    groups = model.config.num_key_value_heads
    hstart, hlen = len(scaffold.head_ids), len(scaffold.history_ids)
    hs = slice(hstart, hstart + hlen)
    cache = rb.forward_ids(model, scaffold.generation_ids).past_key_values
    prompt = rb.slice_cache(cache, 0, cache.get_seq_length())
    n = len(ids)
    rows = []
    gscore = torch.zeros(hlen, device=be.device, dtype=torch.float32)
    for i, token in enumerate(ids):
        out = e1.attn_forward(model, [token], cache, cache.get_seq_length())
        rows.append(torch.stack([e1.group_mean(a, groups)[:, -1, hs] for a in out.attentions]))
        if i >= n - 4:
            layer_scores = [a.float().mean(dim=1)[0, -1, hs] for a in out.attentions]
            gscore += torch.stack(layer_scores).mean(dim=0) / 4
        cache = out.past_key_values
        del out
    if cache.get_seq_length() != len(scaffold.generation_ids) + n:
        raise AssertionError("capture missing a token")
    return (
        cache,
        prompt,
        {
            "global": gscore,
            "snap_raw": torch.stack(rows[-SNAP_WINDOW:]).sum(dim=0),
            "snap_full": torch.stack(rows).sum(dim=0),
        },
    )


@torch.inference_mode()
def query_scores(be, prompt, qids, hstart, hlen):
    groups = be.model.config.num_key_value_heads
    working = rb.clone(prompt)
    out = e1.attn_forward(be.model, qids, working, working.get_seq_length())
    hs = slice(hstart, hstart + hlen)
    return torch.stack([e1.group_mean(a, groups)[:, :, hs].sum(dim=1) for a in out.attentions])


def h_structure(tokenizer, row, text, hids):
    """Align fact spans with the exact string passed to the tokenizer."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != hids:
        raise AssertionError("offset tokenizer IDs differ from H IDs")
    offsets = enc["offset_mapping"]

    def tokens(a, b):
        return [i for i, (x, y) in enumerate(offsets) if y > a and x < b]

    sentences = []
    for m in re.finditer(r"[^.!?\n]+[.!?]?", text):
        facts = [
            f["fact_id"]
            for f in row["facts"]
            if re.search(r"\b" + re.escape(f["entity"]) + r"\b", m[0])
            and re.search(r"\b" + re.escape(f["value"]) + r"\b", m[0])
        ]
        if facts:
            sentences.append({"span": m.span(), "fact_ids": facts, "tokens": tokens(*m.span())})
    facts = {}
    for f in row["facts"]:
        sent = [s for s in sentences if f["fact_id"] in s["fact_ids"]]
        entry = {"sentences": len(sent)}
        for field in ("entity", "value"):
            occ = [
                (mm.span(), tokens(*mm.span()))
                for mm in re.finditer(e1.LIT.format(re.escape(f[field])), text)
            ]
            entry[field] = [t for _, t in occ]
            entry[field + "_in_sentence"] = [
                t for (a, b), t in occ if sent and sent[0]["span"][0] <= a and b <= sent[0]["span"][1]
            ]
        entry["sentence_tokens"] = sent[0]["tokens"] if sent else []
        facts[f["fact_id"]] = entry
    return {"sentences": sentences, "facts": facts}
