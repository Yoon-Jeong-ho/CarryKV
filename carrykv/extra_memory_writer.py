from __future__ import annotations

import random

ROLE_ORDER = ("owner", "assignee", "identifier", "deadline", "status")

RELATION_ROLES = dict(
    zip(
        ("project-owner", "ticket-assignee", "record-identifier", "task-deadline", "entity-status"),
        ROLE_ORDER,
    )
)


def normalize_role_sets(role_sets):
    result = {}
    for role, pools in role_sets.items():
        role = RELATION_ROLES.get(role, role)
        if role not in ROLE_ORDER or role in result:
            raise ValueError("unknown or duplicate role")
        if set(pools) != {"entities", "values"}:
            raise ValueError("only independent entities and values sets accepted")
        result[role] = {}
        for kind, values in pools.items():
            if not isinstance(values, (set, frozenset, list, tuple)):
                raise ValueError("independent vocabulary collection required")
            if any(
                not isinstance(v, str) or not v or v != v.strip() or any(c in v for c in ",[]\n\r")
                for v in values
            ):
                raise ValueError("invalid source vocabulary literal")
            ordered = sorted(set(values), key=lambda v: (v.casefold(), v))
            if len({v.casefold() for v in ordered}) != len(ordered):
                raise ValueError("case-insensitive duplicate vocabulary")
            result[role][kind] = ordered
    if not result:
        raise ValueError("nonempty role vocabulary required")
    return result


def inventory_text(role_sets, *, layout="E_first", seed=0, companion=None):
    """C1/C3; deterministic independent pools, never index-matched pairings."""
    pools = normalize_role_sets(role_sets)
    if layout not in ("E_first", "V_first", "permuted", "V_first_permuted"):
        raise ValueError("unknown inventory layout")
    if companion not in (None, "names_only", "values_only"):
        raise ValueError("unknown companion")
    rng = random.Random(seed)
    lines = []
    for role in ROLE_ORDER:
        if role not in pools:
            continue
        es, vs = list(pools[role]["entities"]), list(pools[role]["values"])
        if layout in ("permuted", "V_first_permuted"):
            rng.shuffle(es)
            rng.shuffle(vs)
        blocks = {"E": "E[" + ",".join(es) + "]", "V": "V[" + ",".join(vs) + "]"}
        kinds = ("V", "E") if layout in ("V_first", "V_first_permuted") else ("E", "V")
        if companion:
            kinds = ("E",) if companion == "names_only" else ("V",)
        lines.append(role + " " + " ".join(blocks[k] for k in kinds))
    return "\n".join(lines)


def untyped_inventory_text(role_sets):
    """C0 merges independent entity/value vocabularies without role labels."""
    pools = normalize_role_sets(role_sets)
    es = sorted({e for p in pools.values() for e in p["entities"]}, key=str.casefold)
    vs = sorted({v for p in pools.values() for v in p["values"]}, key=str.casefold)
    return "Entities (unordered): " + ", ".join(es) + ".\nValues (unordered): " + ", ".join(vs) + "."


def canonicalize_summary(summary, public_vocab, tokenizer=None, budget=128):
    """C2 copies only literals already in S; preserves contamination warnings.

    public_vocab is the public vocabulary, NOT the source-specific fact pools.
    Residual prose/bindings are flagged and never silently certified as clean.
    """
    from .extra_memory_eligibility import parse_inventory

    pools = normalize_role_sets(public_vocab)
    parsed = parse_inventory(summary)
    selected = {}
    warnings = list(parsed["reasons"])
    aggregated = {}
    for section in parsed["section_records"]:
        role = section["role"]
        target = aggregated.setdefault(role, {"E": [], "V": []})
        for kind in ("E", "V"):
            target[kind].extend(section[kind])
    for role, section in aggregated.items():
        if role not in pools:
            warnings.append("unknown_public_role:" + role)
            continue
        sets = {}
        for kind, field in (("E", "entities"), ("V", "values")):
            allowed = {v.casefold() for v in pools[role][field]}
            literals = section[kind]
            sets[field] = set(v for v in literals if v.casefold() in allowed)
            if any(v.casefold() not in allowed for v in literals):
                warnings.append("public_vocabulary_contamination:" + role + ":" + kind)
        if len(sets["entities"]) >= 2 and len(sets["values"]) >= 2:
            selected[role] = sets
    text = inventory_text(selected) if selected else ""
    ids = tokenizer.encode(text, add_special_tokens=False) if tokenizer else None
    if ids is not None and len(ids) > budget:
        warnings.append("canonical_budget_exceeded")
    return {
        "text": text,
        "token_ids": ids,
        "warnings": sorted(set(warnings)),
        "valid_nonempty": bool(text) and (ids is None or len(ids) <= budget),
        "contamination_preserved": bool(warnings),
        "uses_H_Q_gold": False,
        "original_summary": summary,
        "discarded_residual": parsed["residual"],
        "input_boundary": "generated_S_and_public_vocab_only",
        "mode": "S_only_postprocessed_teacher_forced_not_natural",
    }


class TokenTrie:
    """Finite alternatives; exact token paths, no unconstrained tokens."""

    def __init__(self, alternatives):
        self.root = {}
        for ids, value in alternatives:
            if not ids:
                raise ValueError("empty trie alternative")
            node = self.root
            for token in ids:
                node = node.setdefault(token, {})
            if None in node and node[None] != value:
                raise ValueError("tokenizer aliases different alternatives")
            node[None] = value

        def check(node):
            if None in node and len(node) > 1:
                raise ValueError("tokenizer produced prefix-ambiguous alternatives")
            for key, child in node.items():
                if key is not None:
                    check(child)

        check(self.root)


def generate_constrained_summary(model, tokenizer, scaffold, role_sets, budget=128):
    """W2 autoregressive independent sorted subset selection under entire H.

    Fixed grammar tokens and selected tokens share the same per-token forward
    path, including the last token. A budget stop returns the partial output;
    it is never repaired, regenerated, or allowed to exceed the hard cap.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("positive integer budget required")
    pools = normalize_role_sets(role_sets)
    if any(len(p[k]) < 2 for p in pools.values() for k in ("entities", "values")):
        raise ValueError("each covered role needs at least two entities and values")
    import torch

    from .cache import summary_sha256
    from .experiment import forward_ids
    from .protocol_v2 import ContextualSummary

    class BudgetStop(Exception):
        pass

    with torch.inference_mode():
        output = forward_ids(model, scaffold.generation_ids)
        cache, logits = output.past_key_values, output.logits[0, -1]
        generated = []

        def consume(token):
            nonlocal cache, logits
            if len(generated) >= budget:
                raise BudgetStop
            generated.append(token)
            output = forward_ids(model, [token], cache)
            cache, logits = output.past_key_values, output.logits[0, -1]

        def fixed(text):
            for token in tokenizer.encode(text, add_special_tokens=False):
                consume(token)

        def select(options):
            trie = TokenTrie(
                [(tokenizer.encode(text, add_special_tokens=False), value) for text, value in options]
            )
            node = trie.root
            while None not in node:
                allowed = sorted(node)

                indices = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                winner = int(torch.argmax(logits.index_select(0, indices)).item())
                token = allowed[winner]
                consume(token)
                node = node[token]
            return node[None]

        reason = "grammar_complete"
        try:
            for ri, role in enumerate(r for r in ROLE_ORDER if r in pools):
                fixed(("\n" if ri else "") + role + " E[")
                for kind, ending in (("entities", "] V["), ("values", "]")):
                    selected, last = 0, -1
                    values = pools[role][kind]
                    while True:
                        options = []
                        for index in range(last + 1, len(values)):
                            if selected + 1 >= 2:
                                options.append((values[index] + ending, (index, True)))
                            if index < len(values) - 1:
                                options.append((values[index] + ",", (index, False)))
                        last, closed = select(options)
                        selected += 1
                        if closed:
                            break
        except BudgetStop:
            reason = "budget_truncated"
        start = len(scaffold.generation_ids)
        if cache.get_seq_length() != start + len(generated):
            raise AssertionError("constrained summary cache missing consumed token")
        text = tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return ContextualSummary(
            generated, text, summary_sha256(generated), cache, start, scaffold, reason
        )
