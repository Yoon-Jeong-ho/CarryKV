from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from carrykv.cache import rebase_qwen3_cache
from carrykv.cache import slice_cache as slice_cache
from carrykv.experiment import forward_ids
from carrykv.extra_memory_experiment import source_role_sets
from carrykv.extra_memory_writer import inventory_text
from carrykv.natural_binding_v2_scoring import score_answer
from carrykv.protocol_v2 import ASSISTANT_OPEN, INSTRUCTION, Scaffold

BASE_CONFIG = Path(__file__).resolve().parents[1] / "config.json"

READERS = {
    "R0": (
        "When memory uses E[...] and V[...], they denote independent unpaired subject and "
        "candidate-value sets, not index-wise mappings. Explicit fact statements remain mappings.\n"
        "{stem}\nAnswer with only the value itself."
    ),
}

PINNED = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "mistralai/Mistral-7B-Instruct-v0.3": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "google/gemma-2-9b-it": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
}

MEMORY_CAP = 128

ANSWER_CAP = 16


def base_config():
    return json.loads(BASE_CONFIG.read_text())


def clone(cache):
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), i)
    return out


def view(cache):
    """Independent cache object sharing the (never mutated) tensors of ``cache``.

    DynamicLayer.update replaces ``keys``/``values`` by ``torch.cat`` results, so appending to the view never
    writes into the source tensors; values are bit-identical to ``clone`` without copying memory.
    """
    import copy

    out = copy.copy(cache)
    out.layers = [copy.copy(layer) for layer in cache.layers]
    return out


def compose(prefix, summary):
    out = DynamicCache()
    for i, (a, b) in enumerate(zip(prefix.layers, summary.layers, strict=True)):
        out.update(torch.cat((a.keys, b.keys), dim=-2), torch.cat((a.values, b.values), dim=-2), i)
    return out


def equal(a, b):
    return len(a.layers) == len(b.layers) and all(
        x.keys.equal(y.keys) and x.values.equal(y.values)
        for x, y in zip(a.layers, b.layers, strict=True)
    )


def kv_bytes(cache, start=0):
    return sum(
        (
            l.keys[..., start:, :].numel() * l.keys.element_size()
            + l.values[..., start:, :].numel() * l.values.element_size()
        )
        for l in cache.layers
    )


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rotate_keys(keys, old, new, rotary):
    """R(new) R(old)^-1 on keys [1, heads, n, d].

    ``old``/``new`` are LongTensors of shape [n] (shared by all heads) or
    [heads, n] (head-specific source positions).  Phases come from the model's
    own rotary module at both absolute positions (same construction as the
    frozen ``rebase_qwen3_cache``); the denominator covers non-unit scaling.
    """
    heads, n, d = keys.shape[1], keys.shape[2], keys.shape[3]

    def phases(pos):
        pos = pos.to(keys.device)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)
        dummy = torch.empty((pos.shape[0], n, d), device=keys.device, dtype=torch.float32)
        cos, sin = rotary(dummy, pos)
        return cos.float(), sin.float()

    oc, os_ = phases(old)
    nc, ns = phases(new)
    denom = oc.square() + os_.square()
    cd = ((nc * oc + ns * os_) / denom).unsqueeze(0)
    sd = ((ns * oc - nc * os_) / denom).unsqueeze(0)
    if cd.shape[1] not in (1, heads):
        raise ValueError("position/head shape mismatch")
    x = keys.float()
    return (x * cd + _rotate_half(x) * sd).to(keys.dtype)


def rebase_generic(cache, old, new, rotary):
    """Contiguous-or-arbitrary RoPE relocation for every layer; V untouched."""
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(rotate_keys(layer.keys, old, new, rotary), layer.values.clone(), i)
    return out


def _rebase_qwen3_multi_device(cache, old_positions, new_positions, rotary):
    """Same arithmetic as the frozen ``rebase_qwen3_cache`` for a model split over GPUs.

    The rotary module lives on one device; its phases are computed there once and
    moved to each layer's device.  Used only for device_map loads (Qwen3-32B).
    """
    out = DynamicCache()
    phases = {}
    for i, layer in enumerate(cache.layers):
        k, v = layer.keys, layer.values
        if "p" not in phases:
            home = rotary.inv_freq.device
            dummy = torch.empty((1, k.shape[-2], k.shape[-1]), device=home, dtype=torch.float32)
            oc, os_ = rotary(dummy, old_positions.to(home))
            nc, ns = rotary(dummy, new_positions.to(home))
            phases["p"] = ((nc * oc + ns * os_).unsqueeze(1), (ns * oc - nc * os_).unsqueeze(1))
        cos_delta, sin_delta = (t.to(k.device) for t in phases["p"])
        x = k.float()
        out.update((x * cos_delta + _rotate_half(x) * sin_delta).to(k.dtype), v.clone(), i)
    return out


@dataclass
class Backend:
    """Model-family specific token scaffolds.  All pieces are token-ID lists."""

    name: str
    model: object
    tokenizer: object

    def scaffold(self, history: str) -> Scaffold:
        raise NotImplementedError

    def query_ids(self, question: str) -> list[int]:
        raise NotImplementedError

    def full_ids(self, history: str) -> list[int]:
        raise NotImplementedError

    def stop_ids(self) -> set[int]:
        raise NotImplementedError

    def rotary(self):
        return self.model.model.rotary_emb

    def rebase(self, cache, old_start: int, new_start: int):
        n = cache.get_seq_length()
        return rebase_generic(
            cache,
            torch.arange(old_start, old_start + n),
            torch.arange(new_start, new_start + n),
            self.rotary(),
        )

    def forward(self, ids, cache=None, position_start=None):
        """Sliding-window backends override this forward pass to use plain caches."""
        return forward_ids(self.model, ids, cache, position_start)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def shape(self):
        c = self.model.config
        return {
            "model_type": c.model_type,
            "layers": c.num_hidden_layers,
            "kv_heads": c.num_key_value_heads,
            "attention_heads": c.num_attention_heads,
            "head_dim": getattr(c, "head_dim", None),
            "hidden_size": c.hidden_size,
        }

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def teacher_force(self, scaffold: Scaffold, ids: list[int]):
        """[head|H|tail] in one forward, then S one token at a time (frozen path)."""
        cache = forward_ids(self.model, scaffold.generation_ids).past_key_values
        start = len(scaffold.generation_ids)
        for token in ids:
            cache = forward_ids(self.model, [token], cache).past_key_values
        if cache.get_seq_length() != start + len(ids):
            raise AssertionError("teacher-forced capture is missing a token")
        return cache, start

    @torch.inference_mode()
    def generate(self, qids, cache, cap=ANSWER_CAP):
        """Greedy continuation from an independent view (bit-identical to a clone); identical to the frozen loop."""
        working = view(cache)
        position = working.get_seq_length()
        stops = self.stop_ids()
        out = forward_ids(self.model, qids, working, position)
        position += len(qids)
        generated = []
        for _ in range(cap):
            token = int(out.logits[0, -1].argmax().item())
            if token in stops:
                break
            generated.append(token)
            if len(generated) == cap:
                break
            out = forward_ids(self.model, [token], out.past_key_values, position)
            position += 1
        return {
            "answer": self.tokenizer.decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            "answer_token_ids": generated,
        }


class Qwen3Backend(Backend):
    """Exactly the registered Qwen3 scaffolds (thinking disabled by empty think block)."""

    def scaffold(self, history):
        return Scaffold(
            self.encode("<|im_start|>user\n" + INSTRUCTION.format(budget=MEMORY_CAP)),
            self.encode(ASSISTANT_OPEN),
            self.encode(history),
        )

    def query_ids(self, question):
        return (
            self.encode("<|im_end|>\n<|im_start|>user\n")
            + self.encode(question)
            + self.encode(ASSISTANT_OPEN)
        )

    def full_ids(self, history):
        return self.encode("<|im_start|>user\n" + history + ASSISTANT_OPEN)

    def stop_ids(self):
        return {self.tokenizer.eos_token_id}

    def rebase(self, cache, old_start, new_start):
        n = cache.get_seq_length()
        old = torch.arange(old_start, old_start + n).unsqueeze(0)
        new = torch.arange(new_start, new_start + n).unsqueeze(0)
        if len({layer.keys.device for layer in cache.layers}) > 1:
            return _rebase_qwen3_multi_device(cache, old, new, self.model.model.rotary_emb)
        return rebase_qwen3_cache(cache, old, new, self.model.model.rotary_emb, self.model.config)


class TemplateBackend(Backend):
    """Generic chat-template backend (Llama-3.1, Mistral, Gemma-2 ...).

    Segments are cut out of the model's own rendered chat template with unique
    markers and tokenised piecewise; the same ID pieces are used by every arm.
    """

    _H = "CARRYKVHISTORYMARKER7b82"
    _S = "CARRYKVSUMMARYMARKER7b82"

    def _render(self, messages, generation=True):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation
        )

    def _split(self, rendered, marker):
        if rendered.count(marker) != 1:
            raise ValueError("marker must occur once in native rendered prompt")
        return rendered.split(marker)

    def scaffold(self, history):
        h = history.rstrip()
        head, tail = self._split(
            self._render(
                [{"role": "user", "content": INSTRUCTION.format(budget=MEMORY_CAP) + self._H}]
            ),
            self._H,
        )
        return Scaffold(self.encode(head), self.encode(tail), self.encode(h))

    def query_ids(self, question):
        rendered = self._render(
            [
                {"role": "user", "content": "memory"},
                {"role": "assistant", "content": self._S},
                {"role": "user", "content": question},
            ]
        )
        return self.encode(self._split(rendered, self._S)[1])

    def full_ids(self, history):
        """Bare-history source access: the capture prompt without the memory."""
        s = self.scaffold(history)
        return s.generation_ids

    def stop_ids(self):
        stops = self.model.generation_config.eos_token_id
        stops = {stops} if isinstance(stops, int) else set(stops or [])
        stops.add(self.tokenizer.eos_token_id)
        for token in ("<|eot_id|>", "<end_of_turn>", "</s>"):
            i = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(i, int) and i >= 0 and i != self.tokenizer.unk_token_id:
                stops.add(i)
        return {s for s in stops if s is not None}


def load_backend(name, revision=None, device_map=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = revision or PINNED[name]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    kwargs = dict(
        revision=revision, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    )
    if device_map:
        if os.environ.get("RB_MAX_MEMORY"):
            kwargs["max_memory"] = {
                int(k): v for k, v in json.loads(os.environ["RB_MAX_MEMORY"]).items()
            }
        model = AutoModelForCausalLM.from_pretrained(name, device_map=device_map, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to("cuda:0")
    model = model.eval().requires_grad_(False)
    torch.set_grad_enabled(False)
    cls = Qwen3Backend if model.config.model_type == "qwen3" else TemplateBackend
    if model.config.model_type == "qwen3" and (
        model.config.rope_parameters["rope_type"] != "default"
        or any(t != "full_attention" for t in model.config.layer_types)
    ):
        raise ValueError("pure Qwen3 default RoPE required")
    return cls(name, model, tokenizer), revision


ROLES = {"project-owner": ("owner", "project"), "record-identifier": ("identifier", "record")}


def query_text(q, reader, base):
    suffix = " " + base["question_suffix"]
    if not q["question"].endswith(suffix):
        raise ValueError("original query suffix drift")
    stem = q["question"][: -len(suffix)]
    role, noun = ROLES[q["relation"]]
    if stem != f"What is the {role} of {noun} {q['entity']}?":
        raise ValueError("public stem mismatch")
    return READERS[reader].format(stem=stem)


def memory_text(pair):
    """Role-Grouped Global Inventory; consults source facts only (never Q/gold)."""
    return inventory_text(source_role_sets(pair["H0"]), layout="E_first")


def mapping_text(row):
    by_id = {f["fact_id"]: f for f in row["facts"]}
    return ";".join(f"{by_id[i]['entity']}={by_id[i]['value']}" for i in row["fact_order"])


def scored(result, q, base):
    s = score_answer(result["answer"], q, base)
    return {
        **result,
        "correct": s["canonical_content_correct"],
        "canonical_answer": s["canonical_answer"],
        "strict": s["strict_exact_match"],
        "format_error": s["format_error"],
        "parse_rule": s["canonical_parse_rule"],
    }
