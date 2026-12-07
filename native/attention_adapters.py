from __future__ import annotations

import sys

import core as rb
import natrel_retention as e12
import torch


@torch.inference_mode()
def gqa_check_softcap(be, ids, layer_list=None):
    """Grouped-query check with the Gemma-2 soft-cap (tanh(w / c) * c after scaling, before the mask) when
    the config has one, and an explicit decoder-layer list (Gemma-3: model.model.language_model.layers)."""
    model = be.model
    c = model.config
    cap = getattr(c, "attn_logit_softcapping", None)
    layer_list = model.model.layers if layer_list is None else layer_list
    n_rep = c.num_attention_heads // c.num_key_value_heads
    layers = sorted({0, c.num_hidden_layers - 1})
    seen, hooks = {}, []
    for li in layers:
        attn = layer_list[li].self_attn

        def pre(mod, args, kwargs, li=li):
            seen[li] = (
                kwargs["hidden_states"] if "hidden_states" in kwargs else args[0],
                kwargs["position_embeddings"],
            )

        hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        out = e12.e1.attn_forward(model, ids, None, 0)
    finally:
        for h in hooks:
            h.remove()
    report = {
        "n_rep": n_rep,
        "layers": {},
        "softcapping": cap,
        "sinks": hasattr(layer_list[layers[0]].self_attn, "sinks"),
    }
    for li in layers:
        attn = layer_list[li].self_attn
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
            w = torch.matmul(q[0], k[0, g].transpose(0, 1).unsqueeze(0)) * attn.scaling
            w = (torch.tanh(w / cap) * cap if cap else w) + causal
            if hasattr(attn, "sinks"):
                sk = attn.sinks.reshape(-1, 1, 1).expand(-1, s, 1).to(w.dtype)
                comb = torch.cat([w, sk], dim=-1)
                comb = comb - comb.max(dim=-1, keepdim=True).values
                w = torch.softmax(comb, dim=-1, dtype=comb.dtype)[..., :-1].to(q.dtype)
            else:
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


class _ConfigProxy:
    """Text-config view of a multimodal config: attributes of text_config first, then of the full config."""

    def __init__(self, full):
        self._full, self._text = full, full.text_config

    def __getattr__(self, name):
        if hasattr(self._text, name):
            return getattr(self._text, name)
        return getattr(self._full, name)


class Gemma3PlainAdapter(torch.nn.Module):
    """Gemma-3 / gpt-oss (plain-cache backends): every forward on a plain DynamicCache
    (no sliding-window cropping of the cache; the model's own sliding-window mask still applies), as the backend's own
    `forward`/`teacher_force` do; output_attentions passed through; config exposed as the text config (layer/head
    counts) with the full config behind it (the backend's `text_config()` keeps working)."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.model = base.model
        self.config = _ConfigProxy(base.config) if hasattr(base.config, "text_config") else base.config
        self.generation_config = base.generation_config

    def forward(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        use_cache=True,
        logits_to_keep=1,
        output_attentions=False,
    ):
        from transformers.cache_utils import DynamicCache

        if past_key_values is None:
            past_key_values = DynamicCache()
        kw = dict(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
        )
        if output_attentions:
            kw["output_attentions"] = True
        return self.base(**kw)


class PerLayerRotary:
    """Per-layer rotary for the per-head rebase: layer i uses the rotary of its layer type (Gemma3Backend.rotary_for),
    i.e. exactly the formula of Gemma3Backend.rebase (core.rotate_keys) with per-(layer, KV head) old positions."""

    def __init__(self, be):
        self.per_layer = [be.rotary_for(t) for t in be.layer_types()]


def _install_per_layer_rebase():
    mm = e12.mm
    if getattr(mm.rebase_template, "_a2", False):
        return
    original = mm.rebase_template

    def rebase_template(cache, old, new, rotary):
        if not isinstance(rotary, PerLayerRotary):
            return original(cache, old, new, rotary)
        from transformers.cache_utils import DynamicCache

        result = DynamicCache()
        if len(rotary.per_layer) != len(cache.layers):
            raise AssertionError("layer-type list length")
        for i, layer in enumerate(cache.layers):
            o = old[i] if old.ndim == 3 else old
            result.update(
                rb.rotate_keys(layer.keys, o, new, rotary.per_layer[i]), layer.values.clone(), i
            )
        return result

    rebase_template._a2 = True
    mm.rebase_template = rebase_template


class ExaoneAttnAdapter(torch.nn.Module):
    """Wraps the additional backend's `_ExaoneAdapter` (not edited).  Without output_attentions every call is delegated to it
    unchanged; with output_attentions=True the same transformer call additionally returns the eager attention
    probabilities (the remote ExaoneSelfAttention computes them in either case).  Gate (c) checks that the
    attention-enabled capture cache is torch.equal to the backend's own teacher_force cache."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.inner = base.inner
        self.config = base.config
        self.generation_config = base.generation_config

    def forward(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        use_cache=True,
        logits_to_keep=1,
        output_attentions=False,
    ):
        if not output_attentions:
            return self.base(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
            )
        from types import SimpleNamespace

        from transformers.cache_utils import DynamicCache

        if past_key_values is None:
            past_key_values = DynamicCache()
        out = self.inner.transformer(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_attentions=True,
            return_dict=True,
        )
        h = out.last_hidden_state[:, -logits_to_keep:, :]
        return SimpleNamespace(
            logits=self.inner.lm_head(h).float(),
            past_key_values=out.past_key_values,
            attentions=out.attentions,
        )


@torch.inference_mode()
def gqa_check_exaone(be, ids):
    """Grouped-query check for EXAONE (transformer.h[i].attn.attention; scaling 1/sqrt(d), no norm)."""
    import math

    model = be.model
    c = model.config
    n_rep = c.num_attention_heads // c.num_key_value_heads
    blocks = model.inner.transformer.h
    layers = sorted({0, c.num_hidden_layers - 1})
    seen, hooks = {}, []
    for li in layers:
        attn = blocks[li].attn.attention

        def pre(mod, args, kwargs, li=li):
            seen[li] = (
                kwargs["hidden_states"] if "hidden_states" in kwargs else args[0],
                kwargs.get("position_embeddings"),
                kwargs.get("position_ids"),
            )

        hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        out = e12.e1.attn_forward(model, ids, None, 0)
    finally:
        for h in hooks:
            h.remove()
    report = {"n_rep": n_rep, "layers": {}, "layout": "exaone remote"}
    for li in layers:
        attn = blocks[li].attn.attention
        apply_rope = sys.modules[type(attn).__module__].apply_rotary_pos_emb
        x, pe, pos = seen[li]
        b, s, _ = x.shape
        q = attn.q_proj(x).view(b, s, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(b, s, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        cos, sin = pe if pe is not None else attn.rotary(k, position_ids=pos)
        q, k = apply_rope(q, k, cos, sin)
        causal = torch.full((s, s), float("-inf"), device=q.device, dtype=q.dtype).triu(1)
        ref = out.attentions[li][0]
        err = torch.empty(q.shape[1], k.shape[1])
        for g in range(k.shape[1]):
            w = (
                torch.matmul(q[0], k[0, g].transpose(0, 1).unsqueeze(0)) / math.sqrt(attn.head_dim)
                + causal
            )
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


def install():
    load_backend = rb.load_backend

    def load_any(name, revision=None, device_map=None):
        """Load the architecture adapter for the selected checkpoint."""
        import model_adapters as ab

        if name in ab.ADD_PINNED:
            be, rev = ab.load(name, revision, device_map)
            if type(be).__name__ == "Gemma3Backend":
                be.model = Gemma3PlainAdapter(be.model).eval()
                rotary = PerLayerRotary(be)
                be.rotary = lambda: rotary
                _install_per_layer_rebase()
                return be, rev
            if type(be).__name__ == "GptOssBackend":
                be.model = Gemma3PlainAdapter(be.model).eval()
                return be, rev
            if type(be).__name__ == "ExaoneBackend":
                be.model = ExaoneAttnAdapter(be.model).eval()
                return be, rev
            if type(be).__name__ not in ("DatedTemplateBackend", "Llama32Backend"):
                raise NotImplementedError(f"{type(be).__name__}: Unsupported retention backend")
            return be, rev
        return load_backend(name, revision, device_map)

    rb.load_backend = load_any
    gqa = e12.gqa_check

    def gqa_check(be, ids):
        if isinstance(be.model, ExaoneAttnAdapter):
            return gqa_check_exaone(be, ids)
        if isinstance(be.model, Gemma3PlainAdapter):
            lm = be.model.model
            return gqa_check_softcap(
                be, ids, lm.language_model.layers if hasattr(lm, "language_model") else lm.layers
            )
        if getattr(be.model.config, "attn_logit_softcapping", None):
            return gqa_check_softcap(be, ids)
        return gqa(be, ids)

    e12.gqa_check = gqa_check
