from __future__ import annotations

import core as rb
import numpy as np
import torch
from controlled import prepare
from transformers.cache_utils import DynamicCache

FEATS = ("g", "o", "e", "s", "pfx")


def memory_spans(be, text, ids):
    """Token-index spans (within S) of every E/V item, keyed by (relation, kind, item)."""
    enc = be.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    if list(enc["input_ids"]) != list(ids):
        raise AssertionError("offset-mapping ids differ from core encoding")
    offs = enc["offset_mapping"]
    spans = {}
    pos = 0
    for line in text.split("\n"):
        role_word = line.split(" ", 1)[0]
        relation = {v[0]: k for k, v in rb.ROLES.items()}[role_word]
        for kind in ("E", "V"):
            lo = line.index(kind + "[") + 2
            hi = line.index("]", lo)
            c = lo
            for item in line[lo:hi].split(","):
                a, b = pos + c, pos + c + len(item)
                toks = [i for i, (x, y) in enumerate(offs) if x < b and y > a]
                if not toks:
                    raise AssertionError("empty span")
                spans[(relation, kind, item)] = {
                    "tokens": toks,
                    "char": (a, b),
                    "exact": "".join(text[offs[i][0] : offs[i][1]] for i in toks).strip() == item,
                }
                c += len(item) + 1
        pos += len(line) + 1
    return spans


def other_value(pair, hist, entity, relation):
    other = pair["H1" if hist == "H0" else "H0"]
    vals = [f["value"] for f in other["facts"] if f["entity"] == entity and f["relation"] == relation]
    if len(vals) != 1:
        raise AssertionError("entity lookup")
    return vals[0]


@torch.inference_mode()
def attention_readout(be, qids, cache, p, n, span_idx):
    """One forward of Q on a clone; returns {feat: [L, Hq]} at the last Q position and argmax token."""
    working = rb.clone(cache)
    past = working.get_seq_length()
    dev = be.device
    out = be.model(
        input_ids=torch.tensor([qids], device=dev),
        position_ids=torch.arange(past, past + len(qids), device=dev).unsqueeze(0),
        attention_mask=torch.ones((1, past + len(qids)), device=dev, dtype=torch.long),
        past_key_values=working,
        use_cache=True,
        logits_to_keep=1,
        output_attentions=True,
    )
    att = torch.stack([a[0, :, -1, :].float() for a in out.attentions])
    res = {}
    for name, toks in span_idx.items():
        if toks is None:
            res[name] = np.full(att.shape[:2], np.nan, dtype=np.float32)
        else:
            idx = torch.tensor([p + t for t in toks], device=dev)
            res[name] = att.index_select(-1, idx).sum(-1).cpu().numpy()
    res["s"] = att[..., p : p + n].sum(-1).cpu().numpy()
    res["pfx"] = att[..., :p].sum(-1).cpu().numpy()
    return res, int(out.logits[0, -1].argmax().item())


def run_attn_pair(be, pair, base, reader, ref):
    text = rb.memory_text(pair)
    ids = be.encode(text)
    spans = memory_spans(be, text, ids)
    L = be.model.config.num_hidden_layers
    Hq = be.model.config.num_attention_heads
    arr = np.zeros((2, 4, 2, len(FEATS), L, Hq), dtype=np.float32)
    rec = {
        "pair_id": pair["id"],
        "memory_text": text,
        "memory_ids": ids,
        "spans": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in spans.items()},
        "branches": {},
    }
    parity = {"checked": 0, "mismatch": 0, "argmax_mismatch": 0}
    prev_text = None
    for hi, hist in enumerate(("H0", "H1")):
        row = pair[hist]
        states, info = prepare(be, row, ids, ("text", "carry"))
        if prev_text is not None and not rb.equal(prev_text, states["text"]):
            raise AssertionError("Fresh Text cache depends on history")
        prev_text = states["text"]
        p, n = info["P_tokens"], info["S_tokens"]
        answers = []
        for qi, q in enumerate(row["questions"]):
            changed = q["intervention_target"] == "changed"
            opp = other_value(pair, hist, q["entity"], q["relation"])
            if changed == (opp == q["gold"]):
                raise AssertionError("changed flag inconsistent with H0/H1 facts")
            span_idx = {
                "g": spans[(q["relation"], "V", q["gold"])]["tokens"],
                "o": spans[(q["relation"], "V", opp)]["tokens"] if changed else None,
                "e": spans[(q["relation"], "E", q["entity"])]["tokens"],
            }
            question = rb.query_text(q, reader, base)
            qids = be.query_ids(question)
            out = {}
            for ai, arm in enumerate(("text", "carry")):
                feats, top = attention_readout(be, qids, states[arm], p, n, span_idx)
                for fi, f in enumerate(FEATS):
                    arr[hi, qi, ai, fi] = feats[f]
                res = rb.scored(be.generate(qids, states[arm]), q, base)
                first = res["answer_token_ids"][0] if res["answer_token_ids"] else None
                res["attn_forward_argmax"] = top
                if first is not None and first != top:
                    parity["argmax_mismatch"] += 1
                if ref is not None:
                    old = ref["branches"][hist]["answers"][qi]
                    if old["query_id"] != q["id"]:
                        raise AssertionError("reference query drift")
                    same = old["arms"][arm]["answer_token_ids"] == res["answer_token_ids"]
                    parity["checked"] += 1
                    parity["mismatch"] += not same
                    res["archived_id_parity"] = same
                out[arm] = res
            answers.append(
                {
                    "query_id": q["id"],
                    "entity": q["entity"],
                    "relation": q["relation"],
                    "gold": q["gold"],
                    "opposite": opp if changed else None,
                    "changed": q["intervention_target"],
                    "fact_id": q["fact_id"],
                    "arms": out,
                }
            )
        rec["branches"][hist] = {
            "info": {k: v for k, v in info.items() if k != "prefix_token_ids"},
            "answers": answers,
        }
        del states
    rec["parity"] = parity
    return rec, arr


def by_layer(heads):
    out = {}
    for l, g in heads:
        out.setdefault(int(l), []).append(int(g))
    return out


def patched(base_cache, src_cache, heads, p, which):
    """Copy of base_cache; for (layer, kv) in heads, S positions [p:] of K (and V) from src_cache."""
    hl = by_layer(heads)
    out = DynamicCache()
    for i, (a, b) in enumerate(zip(base_cache.layers, src_cache.layers, strict=True)):
        k, v = a.keys.clone(), a.values.clone()
        if i in hl:
            idx = torch.tensor(hl[i], device=k.device)
            if "k" in which:
                k[:, idx, p:, :] = b.keys[:, idx, p:, :]
            if "v" in which:
                v[:, idx, p:, :] = b.values[:, idx, p:, :]
        out.update(k, v, i)
    return out


def ans(be, qids, cache, q, base):
    r = rb.scored(be.generate(qids, cache), q, base)
    return {
        "answer": r["answer"],
        "ids": r["answer_token_ids"],
        "correct": r["correct"],
        "canonical": r["canonical_answer"],
        "format_error": r["format_error"],
    }


def run_causal_pair(be, pair, base, reader, conds, parts):
    text = rb.memory_text(pair)
    ids = be.encode(text)
    st, P = {}, None
    for hist in ("H0", "H1"):
        states, info = prepare(be, pair[hist], ids, ("text", "carry"))
        st[hist] = states
        P = info["P_tokens"] if P is None else P
        if P != info["P_tokens"]:
            raise AssertionError("P drift")
    if not rb.equal(st["H0"]["text"], st["H1"]["text"]):
        raise AssertionError("Fresh Text depends on history")
    L, G = be.model.config.num_hidden_layers, be.model.config.num_key_value_heads
    all_heads = [[l, g] for l in range(L) for g in range(G)]
    qinfo = {}
    for hist in ("H0", "H1"):
        for q in pair[hist]["questions"]:
            question = rb.query_text(q, reader, base)
            qinfo[(hist, q["id"])] = (q, be.query_ids(question), question)
    rec = {"pair_id": pair["id"], "P_tokens": P, "S_tokens": len(ids), "B1": {}, "B2": {}}
    names = list(conds)
    if "B1" in parts:
        for c in ["none"] + names:
            heads = [] if c == "none" else conds[c]
            res = {}
            for hist in ("H0", "H1"):
                cache = patched(st[hist]["carry"], st[hist]["text"], heads, P, "k")
                res[hist] = [
                    {
                        "qid": q["id"],
                        "changed": q["intervention_target"],
                        "entity": q["entity"],
                        **ans(be, qinfo[(hist, q["id"])][1], cache, q, base),
                    }
                    for q in pair[hist]["questions"]
                ]
            rec["B1"][c] = res
    if "B2" in parts:
        for c in ["none", "all"] + names:
            heads = [] if c == "none" else (all_heads if c == "all" else conds[c])
            res = {}
            for donor, recv in (("H0", "H1"), ("H1", "H0")):
                cache = patched(st[recv]["carry"], st[donor]["carry"], heads, P, "k")
                rows = []
                for q in pair[recv]["questions"]:
                    if q["intervention_target"] != "changed":
                        continue
                    dq = [
                        x
                        for x in pair[donor]["questions"]
                        if x["entity"] == q["entity"] and x["relation"] == q["relation"]
                    ]
                    if len(dq) != 1 or qinfo[(donor, dq[0]["id"])][2] != qinfo[(recv, q["id"])][2]:
                        raise AssertionError("donor/receiver question mismatch")
                    r = ans(be, qinfo[(recv, q["id"])][1], cache, q, base)
                    r["donor_following"] = rb.scored(
                        {"answer": r["answer"], "answer_token_ids": r["ids"]}, dq[0], base
                    )["correct"]
                    r["receiver_following"] = r.pop("correct")
                    rows.append({"qid": q["id"], "entity": q["entity"], **r})
                res[f"{donor}to{recv}"] = rows
            rec["B2"][c] = res
    return rec
