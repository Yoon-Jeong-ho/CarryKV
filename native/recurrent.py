from __future__ import annotations

import copy
import time

import core as rb
import torch

MODEL = "tiiuae/falcon-mamba-7b-instruct"

REVISION = "b250fc9399d14f56aca18e9ea70bbfb1f73479eb"

CACHE_DTYPE = torch.float32


class MambaBackend(rb.TemplateBackend):
    def shape(self):
        c = self.model.config
        return {
            "model_type": c.model_type,
            "layers": c.num_hidden_layers,
            "hidden_size": c.hidden_size,
            "intermediate_size": c.intermediate_size,
            "state_size": c.state_size,
            "conv_kernel": c.conv_kernel,
            "time_step_rank": c.time_step_rank,
        }

    def stop_ids(self):
        stops = super().stop_ids()
        i = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(i, int) and i >= 0:
            stops.add(i)
        return stops


def load(memory_fraction=None):
    from transformers import AutoTokenizer, FalconMambaForCausalLM

    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = FalconMambaForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16
    ).to("cuda:0")
    model = model.eval().requires_grad_(False)
    torch.set_grad_enabled(False)
    return MambaBackend(MODEL, model, tok)


def new_cache(be, batch=1):
    from transformers.models.falcon_mamba.modeling_falcon_mamba import FalconMambaCache

    return FalconMambaCache(be.model.config, batch, dtype=CACHE_DTYPE, device=be.device)


@torch.inference_mode()
def prefill(be, ids):
    """One prefill call over the whole sequence (built-in path with cache_init)."""
    if len(ids) < be.model.config.conv_kernel:
        raise ValueError("prefill shorter than conv kernel")
    cache = new_cache(be)
    out = be.model(
        input_ids=torch.tensor([ids], device=be.device),
        cache_params=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert out.cache_params is cache and cache.has_previous_state
    return cache, out.logits[0, -1].float()


def stack(be, caches):
    out = new_cache(be, len(caches))
    for i in range(len(out.conv_states)):
        out.conv_states[i].copy_(torch.cat([copy.deepcopy(c.conv_states[i]) for c in caches]))
        out.ssm_states[i].copy_(torch.cat([copy.deepcopy(c.ssm_states[i]) for c in caches]))
    out.has_previous_state = True
    return out


def state_bytes(cache, dtype=None):
    el = (
        (lambda t: t.element_size())
        if dtype is None
        else (lambda t: torch.empty((), dtype=dtype).element_size())
    )
    return sum(t[:1].numel() * el(t) for t in (*cache.conv_states, *cache.ssm_states))


@torch.inference_mode()
def step(be, cache, tokens):
    out = be.model(
        input_ids=torch.tensor(tokens, device=be.device).view(-1, 1),
        cache_params=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    return out.logits[:, -1].float()


@torch.inference_mode()
def decode(be, caches, qids, cap=rb.ANSWER_CAP, first_logits=None):
    """Feed Q token by token from deep copies of ``caches`` (batched), then greedy decode.

    If ``first_logits`` is given, Q is assumed already consumed (single-prefill reference):
    caches must then hold the post-Q state and first_logits the [B, V] logits after Q.
    """
    stops = be.stop_ids()
    work = stack(be, caches)
    b = len(caches)
    if first_logits is None:
        for t in qids:
            logits = step(be, work, [t] * b)
    else:
        logits = first_logits
    first = logits.clone()
    gen = [[] for _ in range(b)]
    done = [False] * b
    for _ in range(cap):
        nxt = logits.argmax(-1).tolist()
        for r in range(b):
            if done[r]:
                continue
            if nxt[r] in stops:
                done[r] = True
                continue
            gen[r].append(nxt[r])
            if len(gen[r]) == cap:
                done[r] = True
        if all(done):
            break
        feed = [g[-1] if g else 0 for g in gen]
        logits = step(be, work, feed)
    res = [
        {
            "answer": be.tokenizer.decode(
                g, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            "answer_token_ids": g,
        }
        for g in gen
    ]
    return res, first


def pair_inputs(be, pair, base, reader):
    s_text = rb.memory_text(pair)
    s_ids = be.encode(s_text)
    if not s_ids or len(s_ids) > rb.MEMORY_CAP:
        raise ValueError("S exceeds cap; do not trim")
    sc = {n: be.scaffold(pair[n]["history_text"]) for n in ("H0", "H1")}
    if sc["H0"].prefix_ids != sc["H1"].prefix_ids:
        raise AssertionError("P differs between histories")
    m_text = rb.mapping_text(pair["H0"])
    if m_text != rb.mapping_text(pair["H1"]):
        pass
    qs = []
    for qa, qb in zip(pair["H0"]["questions"], pair["H1"]["questions"], strict=True):
        ta, tb = rb.query_text(qa, reader, base), rb.query_text(qb, reader, base)
        if (
            ta != tb
            or qa["entity"] != qb["entity"]
            or qa["intervention_target"] != qb["intervention_target"]
        ):
            raise AssertionError("Q not token-identical across histories")
        qs.append((ta, be.query_ids(ta)))
    return s_text, s_ids, sc, qs


@torch.inference_mode()
def build_states(be, pair, s_ids, sc, arms):
    p = sc["H0"].prefix_ids
    states, info = {}, {}
    if "text" in arms:
        states["text"] = prefill(be, p + s_ids)[0]
    for n in ("H0", "H1"):
        g = sc[n].generation_ids
        if "carry_state" in arms:
            states[("carry_state", n)] = prefill(be, g + s_ids)[0]
        info[n] = {
            "H_tokens": len(sc[n].history_ids),
            "P_tokens": len(p),
            "S_tokens": len(s_ids),
            "capture_tokens": len(g) + len(s_ids),
            "full_tokens": len(g),
        }
    return states, info


def slots(arms):
    """Ordered batch rows: (arm, branch-or-None)."""
    out = []
    if "text" in arms:
        out.append(("text", None))
    for n in ("H0", "H1"):
        for arm in ("carry_state",):
            if arm in arms:
                out.append((arm, n))
    return out


def run_pair(be, pair, base, reader, arms):
    s_text, s_ids, sc, qs = pair_inputs(be, pair, base, reader)
    t0 = time.monotonic()
    states, info = build_states(be, pair, s_ids, sc, arms)
    t_prefill = time.monotonic() - t0
    rows = slots(arms)
    caches = [states["text"] if a == "text" else states[(a, n)] for a, n in rows]
    branches = {n: {"info": info[n], "answers": []} for n in ("H0", "H1")}
    for qi, (question, qids) in enumerate(qs):
        res, _ = decode(be, caches, qids)
        got = {(a, n): r for (a, n), r in zip(rows, res)}
        for n in ("H0", "H1"):
            q = pair[n]["questions"][qi]
            out = {}
            for arm in arms:
                r = got[(arm, None)] if arm == "text" else got[(arm, n)]
                out[arm] = rb.scored(dict(r), q, base)
            branches[n]["answers"].append(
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
    for a, b in zip(branches["H0"]["answers"], branches["H1"]["answers"], strict=True):
        if (
            "text" in arms
            and a["arms"]["text"]["answer_token_ids"] != b["arms"]["text"]["answer_token_ids"]
        ):
            raise AssertionError("Fresh Text answers differ between histories")
    return {
        "pair_id": pair["id"],
        "reader": reader,
        "memory_text": s_text,
        "memory_ids": s_ids,
        "branches": branches,
        "batch_rows": [f"{a}|{n}" for a, n in rows],
        "state_bytes_stored_fp32": state_bytes(caches[0]),
        "state_bytes_bf16_equiv": state_bytes(caches[0], torch.bfloat16),
        "prefill_seconds": t_prefill,
    }
