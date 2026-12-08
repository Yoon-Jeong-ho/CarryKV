from __future__ import annotations

import re

import core as rb
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

SNAP_WINDOW = 32

SNAP_KERNEL = 5


def sink_recent(length, count):
    if not 4 <= count <= length:
        raise ValueError("sink4 requires 4 <= K <= H length")
    return list(range(4)) + list(range(length - (count - 4), length))


def topk_sorted(scores, count):
    """scores [..., n] float -> LongTensor [..., count]; stable lower-position ties, source order."""
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite scores")
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :count]
    return order.sort(dim=-1).values


def global_topk(scores, count):
    """Exact mirror of w6_history_retention.attention_mask."""
    return sorted(torch.argsort(scores, descending=True, stable=True)[:count].tolist())


def pool(scores):
    """SnapKV default: 1-D avg-pool, kernel 5, stride 1, same (zero, count_include_pad) padding along H."""
    shape = scores.shape
    flat = scores.reshape(-1, 1, shape[-1])
    return F.avg_pool1d(flat, kernel_size=SNAP_KERNEL, stride=1, padding=SNAP_KERNEL // 2).reshape(
        shape
    )


def gather_global(cache, indices):
    result = DynamicCache()
    for i, layer in enumerate(cache.layers):
        index = torch.tensor(indices, device=layer.keys.device)
        result.update(layer.keys.index_select(-2, index), layer.values.index_select(-2, index), i)
    return result


def gather_heads(cache, absolute):
    """absolute LongTensor [L, G, K] -> per-layer K/V [1, G, K, d] gathered per KV head."""
    result = DynamicCache()
    for i, layer in enumerate(cache.layers):
        idx = absolute[i].to(layer.keys.device)
        d = layer.keys.shape[-1]
        e = idx[:, :, None].expand(-1, -1, d)
        result.update(
            layer.keys[0].gather(1, e).unsqueeze(0), layer.values[0].gather(1, e).unsqueeze(0), i
        )
    return result


def _rot_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rebase_heads(cache, old, new, rotary):
    """Frozen two-phase Qwen3 RoPE relocation (same formula as rebase_selected / rebase_qwen3_cache,
    no denominator) with per-layer, per-KV-head old positions.  old: [L, G, K] or [1, K]; new: [1, K]."""
    result = DynamicCache()
    for i, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values
        n, d = k.shape[2], k.shape[3]
        o = old[i] if old.ndim == 3 else old
        dummy = torch.empty((1, n, d), device=k.device, dtype=torch.float32)
        oc, os_ = rotary(dummy, o.to(k.device))
        nc, ns = rotary(dummy, new.to(k.device))
        cosine = (nc * oc + ns * os_).unsqueeze(0)
        sine = (ns * oc - nc * os_).unsqueeze(0)
        x = k.float()
        result.update((x * cosine + _rot_half(x) * sine).to(k.dtype), v.clone(), i)
    return result


def retained_cache(be, captured, prefix, hstart, relative, p):
    """relative: list (global) or LongTensor [L, G, K] (head-specific) of H-relative positions."""
    if isinstance(relative, list):
        k = len(relative)
        if relative != sorted(set(relative)):
            raise AssertionError("global mask must be distinct/sorted")
        absolute = [hstart + i for i in relative]
        sel = gather_global(captured, absolute)
        old = torch.tensor([absolute])
    else:
        k = relative.shape[-1]
        if not (relative[..., 1:] > relative[..., :-1]).all():
            raise AssertionError("head masks must be distinct/sorted")
        old = relative.cpu() + hstart
        sel = gather_heads(captured, old)
    new = torch.arange(p, p + k).unsqueeze(0)
    reb = rebase_heads(sel, old, new, be.rotary())
    if any(not a.values.equal(b.values) for a, b in zip(sel.layers, reb.layers, strict=True)):
        raise AssertionError("V modified")
    cache = rb.compose(prefix, reb)
    if cache.get_seq_length() != p + k or not rb.equal(rb.slice_cache(cache, 0, p), prefix):
        raise AssertionError("fresh P / budget geometry failed")
    return cache


def attn_forward(model, ids, cache, position):
    device = next(model.parameters()).device
    past = cache.get_seq_length() if cache is not None else 0
    out = model(
        input_ids=torch.tensor([ids], device=device),
        position_ids=torch.arange(position, position + len(ids), device=device).unsqueeze(0),
        attention_mask=torch.ones((1, past + len(ids)), dtype=torch.long, device=device),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        output_attentions=True,
    )
    if len(out.attentions) != model.config.num_hidden_layers or any(a is None for a in out.attentions):
        raise AssertionError("all-layer eager attention required")
    return out


def group_mean(a, groups):
    """a [1, Hq, ...] -> float [G, ...] mean over the query heads of each KV group (repeat_kv order)."""
    a = a[0].float()
    return a.reshape(groups, a.shape[0] // groups, *a.shape[1:]).mean(dim=1)


@torch.inference_mode()
def capture(be, scaffold, ids, *, h2o=False):
    """[head|H|tail] in one forward then S token by token, all with attentions; returns scores."""
    model = be.model
    groups = model.config.num_key_value_heads
    hstart, hlen = len(scaffold.head_ids), len(scaffold.history_ids)
    hs = slice(hstart, hstart + hlen)
    out = attn_forward(model, scaffold.generation_ids, None, 0)

    scores = {}
    if h2o:
        scores["h2o_acc"] = torch.stack(
            [group_mean(a, groups)[:, :, hs].sum(dim=1) for a in out.attentions]
        )
    cache = out.past_key_values
    del out
    torch.cuda.empty_cache()
    prompt = rb.slice_cache(cache, 0, cache.get_seq_length())
    n = len(ids)
    rows = []
    gscore = torch.zeros(hlen, device=be.device, dtype=torch.float32)
    for i, token in enumerate(ids):
        past = cache.get_seq_length()
        out = attn_forward(model, [token], cache, past)
        r = torch.stack([group_mean(a, groups)[:, -1, hs] for a in out.attentions])
        rows.append(r)
        if h2o:
            scores["h2o_acc"] += r
        if i >= n - 4:
            layer_scores = [a.float().mean(dim=1)[0, -1, hs] for a in out.attentions]
            gscore += torch.stack(layer_scores).mean(dim=0) / 4
        cache = out.past_key_values
    if cache.get_seq_length() != len(scaffold.generation_ids) + n:
        raise AssertionError("capture missing a token")
    snap = torch.stack(rows[-SNAP_WINDOW:]).sum(dim=0)
    snap_full = torch.stack(rows).sum(dim=0)
    return cache, prompt, {**scores, "global": gscore, "snap_raw": snap, "snap_full": snap_full}


@torch.inference_mode()
def query_scores(be, prompt, qids, hstart, hlen):
    groups = be.model.config.num_key_value_heads
    working = rb.clone(prompt)
    out = attn_forward(be.model, qids, working, working.get_seq_length())
    hs = slice(hstart, hstart + hlen)
    return torch.stack([group_mean(a, groups)[:, :, hs].sum(dim=1) for a in out.attentions])


LIT = r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])"


def h_structure(tokenizer, row, hids):
    enc = tokenizer(row["history_text"], add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != hids:
        raise AssertionError("offset tokenizer IDs differ from H IDs")
    offsets = enc["offset_mapping"]
    text = row["history_text"]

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
                for mm in re.finditer(LIT.format(re.escape(f[field])), text)
            ]
            entry[field] = [t for _, t in occ]
            entry[field + "_in_sentence"] = [
                t for (a, b), t in occ if sent and sent[0]["span"][0] <= a and b <= sent[0]["span"][1]
            ]
        entry["sentence_tokens"] = sent[0]["tokens"] if sent else []
        facts[f["fact_id"]] = entry
    return {"sentences": sentences, "facts": facts}


def coverage(mask, fact):
    """mask bool [L, G, Hlen]; fraction of (layer, head) masks containing a complete occurrence."""

    def contains(occs):
        if not occs:
            return torch.zeros(mask.shape[:2], dtype=torch.bool, device=mask.device)
        return torch.stack([mask[:, :, occ].all(dim=-1) for occ in occs]).any(dim=0)

    out = {}
    for tag, suf in (("any", ""), ("sent", "_in_sentence")):
        e, v = contains(fact["entity" + suf]), contains(fact["value" + suf])
        out[tag] = {
            "entity": e.float().mean().item(),
            "value": v.float().mean().item(),
            "both": (e & v).float().mean().item(),
        }
    sent = fact["sentence_tokens"]
    out["sentence_complete"] = mask[:, :, sent].all(dim=-1).float().mean().item() if sent else 0.0
    return out


def to_mask(relative, shape, device):
    m = torch.zeros(shape, dtype=torch.bool, device=device)
    if isinstance(relative, list):
        m[:, :, relative] = True
    else:
        m.scatter_(-1, relative.to(device), True)
    return m
