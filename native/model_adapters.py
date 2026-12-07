from __future__ import annotations

import json
import os
from types import SimpleNamespace

import core as rb
import torch
from transformers.cache_utils import DynamicCache

from carrykv.protocol_v2 import Scaffold

ADD_PINNED = {
    "meta-llama/Llama-3.2-3B-Instruct": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-14B-Instruct": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct": "0ff6b5ec7c13b049b253a16a889aa269e6b79a94",
    "google/gemma-3-12b-it": "96b6f1eccf38110c56df3a15bffe176da04bfd80",
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
}

FIXED_DATE_LLAMA = "26 Nov 2026"

FIXED_DATE_ISO = "2024-07-26"


class DatedTemplateBackend(rb.TemplateBackend):
    template_kwargs: dict = {}

    def _render(self, messages, generation=True):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation, **self.template_kwargs
        )


class PlainCacheBackend(DatedTemplateBackend):
    """All forwards on plain DynamicCache objects (no sliding-window cropping)."""

    def forward(self, ids, cache=None, position_start=None):
        return rb.forward_ids(
            self.model, ids, DynamicCache() if cache is None else cache, position_start
        )

    @torch.inference_mode()
    def teacher_force(self, scaffold, ids):
        cache = self.forward(scaffold.generation_ids).past_key_values
        start = len(scaffold.generation_ids)
        for token in ids:
            cache = self.forward([token], cache).past_key_values
        if cache.get_seq_length() != start + len(ids) or any(
            l.keys.shape[-2] != start + len(ids) for l in cache.layers
        ):
            raise AssertionError("teacher-forced capture is missing a token")
        return cache, start


class Gemma3Backend(PlainCacheBackend):
    def text_config(self):
        return self.model.config.text_config

    def language_model(self):
        return self.model.model.language_model

    def layer_types(self):
        return list(self.text_config().layer_types)

    def rotary_for(self, layer_type):
        rot = self.language_model().rotary_emb
        home = next(iter(rot.buffers())).device

        def f(x, pos):
            if x.device == home:
                return rot(x, pos, layer_type)
            c, s = rot(x.to(home), pos.to(home), layer_type)
            return c.to(x.device), s.to(x.device)

        return f

    def rebase(self, cache, old_start, new_start, rotary_override=None):
        n = cache.get_seq_length()
        old, new = torch.arange(old_start, old_start + n), torch.arange(new_start, new_start + n)
        out = DynamicCache()
        for i, (layer, kind) in enumerate(zip(cache.layers, self.layer_types(), strict=True)):
            rot = self.rotary_for(rotary_override(kind) if rotary_override else kind)
            out.update(rb.rotate_keys(layer.keys, old, new, rot), layer.values.clone(), i)
        return out

    def shape(self):
        c = self.text_config()
        return {
            "model_type": c.model_type,
            "layers": c.num_hidden_layers,
            "kv_heads": c.num_key_value_heads,
            "attention_heads": c.num_attention_heads,
            "head_dim": c.head_dim,
            "hidden_size": c.hidden_size,
            "layer_types": {t: c.layer_types.count(t) for t in set(c.layer_types)},
            "sliding_window": c.sliding_window,
        }


class GptOssBackend(PlainCacheBackend):
    template_kwargs = {"strftime_now": lambda fmt: FIXED_DATE_ISO}
    FINAL = "<|channel|>final<|message|>"

    def layer_types(self):
        return list(self.model.config.layer_types)

    def rotary(self):
        rot = self.model.model.rotary_emb

        def full(x, pos):
            c, s = rot(x, pos)
            return torch.cat((c, c), dim=-1), torch.cat((s, s), dim=-1)

        return full

    def scaffold(self, history):
        s = super().scaffold(history)
        return Scaffold(s.head_ids, s.tail_ids + self.encode(self.FINAL), s.history_ids)

    def query_ids(self, question):
        return super().query_ids(question) + self.encode(self.FINAL)

    def stop_ids(self):
        stops = super().stop_ids()
        for token in ("<|return|>", "<|end|>", "<|call|>"):
            stops.add(self.tokenizer.convert_tokens_to_ids(token))
        return stops

    def shape(self):
        out = super().shape()
        c = self.model.config
        out.update(
            layer_types={t: c.layer_types.count(t) for t in set(c.layer_types)},
            sliding_window=c.sliding_window,
            experts=c.num_local_experts,
        )
        return out


class _ExaoneAdapter(torch.nn.Module):
    """forward(input_ids, position_ids, attention_mask, past_key_values, use_cache, logits_to_keep)."""

    def __init__(self, model):
        super().__init__()
        self.inner = model
        self.config = model.config
        self.generation_config = model.generation_config

    def forward(
        self, input_ids, position_ids, attention_mask, past_key_values, use_cache=True, logits_to_keep=1
    ):
        if past_key_values is None:
            past_key_values = DynamicCache()
        out = self.inner.transformer(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        h = out.last_hidden_state[:, -logits_to_keep:, :]
        return SimpleNamespace(
            logits=self.inner.lm_head(h).float(), past_key_values=out.past_key_values
        )


def _repair_exaone_rotary(model):
    """transformers 5 materialises the remote module's non-persistent ``inv_freq`` buffers uninitialised (they are
    created on the meta device and never re-initialised).  Recompute them with the module's own rope_init_fn
    (llama3; equals the closed-form llama3 frequencies exactly, checked 2026-11-26)."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "ExaoneRotaryEmbedding":
            dev = mod.inv_freq.device
            inv, scale = mod.rope_init_fn(mod.config, dev)
            mod.register_buffer("inv_freq", inv.to(dev), persistent=False)
            mod.original_inv_freq = mod.inv_freq
            mod.attention_scaling = scale
            n += 1
    if n == 0:
        raise AssertionError("no EXAONE rotary module found")
    return n


class ExaoneBackend(DatedTemplateBackend):
    def rotary(self):
        return self.model.inner.transformer.rotary

    def shape(self):
        c = self.model.config
        return {
            "model_type": c.model_type,
            "layers": c.num_layers,
            "kv_heads": c.num_key_value_heads,
            "attention_heads": c.num_attention_heads,
            "head_dim": c.hidden_size // c.num_attention_heads,
            "hidden_size": c.hidden_size,
        }


def load(name, revision=None, device_map=None, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = revision or ADD_PINNED[name]
    remote = name.startswith("LGAI-EXAONE/")
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, local_files_only=True, trust_remote_code=remote
    )
    kwargs = dict(revision=revision, local_files_only=True, dtype=dtype, attn_implementation="eager")
    if remote:
        kwargs["trust_remote_code"] = True
    if name.startswith("openai/gpt-oss"):
        kwargs["experts_implementation"] = "eager"
    if device_map:
        if os.environ.get("RB_MAX_MEMORY"):
            kwargs["max_memory"] = {
                int(k): v for k, v in json.loads(os.environ["RB_MAX_MEMORY"]).items()
            }
        model = AutoModelForCausalLM.from_pretrained(name, device_map=device_map, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to(
            os.environ.get("AB_DEVICE", "cuda:0")
        )
    if dtype == torch.float32:
        model = model.float()
    model = model.eval().requires_grad_(False)
    torch.set_grad_enabled(False)
    mt = model.config.model_type
    if mt in ("llama", "qwen2"):
        if mt == "qwen2" and getattr(model.config, "use_sliding_window", False):
            raise ValueError("Qwen2 sliding window in use: not covered")
        cls = DatedTemplateBackend
        if "Llama-3.2" in name:
            cls = type(
                "Llama32Backend",
                (DatedTemplateBackend,),
                {"template_kwargs": {"date_string": FIXED_DATE_LLAMA}},
            )
        if any(t != "full_attention" for t in (getattr(model.config, "layer_types", None) or [])):
            raise ValueError("unexpected non-full attention layers")
    elif mt == "gemma3":
        cls = Gemma3Backend
    elif mt == "gpt_oss":
        cls = GptOssBackend
    elif mt == "exaone":
        _repair_exaone_rotary(model)
        model = _ExaoneAdapter(model).eval()
        cls = ExaoneBackend
    else:
        raise ValueError(f"no validated backend for model_type {mt}")
    return cls(name, model, tokenizer), revision


def load_any(name, revision=None, device_map=None, dtype=torch.bfloat16):
    """Old models -> core.load_backend (unchanged); additional models -> load()."""
    if name in ADD_PINNED:
        return load(name, revision, device_map, dtype)
    if dtype != torch.bfloat16:
        raise ValueError("old models only in BF16")
    return rb.load_backend(name, revision, device_map)
