from __future__ import annotations

import contextlib
import time

import core as rb
import natrel as nr
import torch

BASE_INSTRUCTION = rb.INSTRUCTION

LINE = "A question that will be asked later: "


@contextlib.contextmanager
def instruction(text):
    old = rb.INSTRUCTION
    rb.INSTRUCTION = text
    try:
        yield
    finally:
        rb.INSTRUCTION = old


def esc(s):
    return s.replace("{", "{{").replace("}", "}}")


def make_scaffold(be, history, q, variant):
    """variant 'none' (query-independent, through the same path), 'before' (primary)."""
    if variant == "none":
        with instruction(BASE_INSTRUCTION):
            return be.scaffold(history)
    if variant == "before":
        if BASE_INSTRUCTION.count("\nHistory:\n") != 1:
            raise AssertionError("instruction layout")
        text = BASE_INSTRUCTION.replace("\nHistory:\n", "\n" + LINE + esc(q) + "\nHistory:\n")
        with instruction(text):
            return be.scaffold(history)
    raise ValueError(variant)


def insertion_check(be, orig, new, q, variant):
    """Gate 3: the scaffolds differ only by the inserted line (token ids)."""
    part = "head_ids" if variant == "before" else "tail_ids"
    same = [x for x in ("head_ids", "tail_ids", "history_ids") if x != part]
    for x in same:
        if getattr(orig, x) != getattr(new, x):
            raise AssertionError(f"gate 3: {x} differs")
    o, n = getattr(orig, part), getattr(new, part)
    a = 0
    while a < len(o) and a < len(n) and o[a] == n[a]:
        a += 1
    b = 0
    while b < len(o) - a and b < len(n) - a and o[len(o) - 1 - b] == n[len(n) - 1 - b]:
        b += 1
    if a + b != len(o):
        raise AssertionError(f"gate 3: original {part} is not prefix+suffix of the new one")
    middle = be.tokenizer.decode(
        n[a : len(n) - b], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if middle.strip() != (LINE + q).strip():
        raise AssertionError(f"gate 3: inserted text {middle!r}")
    return len(n) - len(o)


@torch.inference_mode()
def run_pair(be, pair, cohort, ref, calibrate, base, variant):
    natrel = cohort == "natrel"
    text = pair["memory_text"] if natrel else rb.memory_text(pair)
    ids = be.encode(text)
    k = len(ids)
    gates = {
        "qi_carry_checked": 0,
        "qi_carry_mismatch": 0,
        "memory_ids_equal": int(ids == ref["memory_ids"]),
        "question_checked": 0,
        "question_mismatch": 0,
        "p_tokens_equal": 0,
        "p_tokens_checked": 0,
        "insertion_checked": 0,
        "insertion_ok": 0,
        "determinism_checked": 0,
        "determinism_equal": 0,
    }
    if ids != ref["memory_ids"]:
        raise AssertionError("gate 2: S ids differ from the archive")
    branches = {}
    for name in ("H0", "H1"):
        row = pair[name]
        t0 = time.monotonic()
        orig = be.scaffold(row["history_text"])
        sc0 = make_scaffold(be, row["history_text"], None, "none")
        if (sc0.head_ids, sc0.tail_ids, sc0.history_ids) != (
            orig.head_ids,
            orig.tail_ids,
            orig.history_ids,
        ):
            raise AssertionError("query-independent path differs from be.scaffold")
        p = len(orig.prefix_ids)
        gates["p_tokens_checked"] += 1
        gates["p_tokens_equal"] += int(p == ref["branches"][name]["info"]["P_tokens"])
        if p != ref["branches"][name]["info"]["P_tokens"]:
            raise AssertionError("gate 2: P length differs from the archive")
        prefix = rb.forward_ids(be.model, orig.prefix_ids).past_key_values
        qs = row["questions"]
        questions = [
            nr.READER.format(question=q["question"]) if natrel else rb.query_text(q, "R0", base)
            for q in qs
        ]
        stems = [
            q["question"]
            if natrel
            else "What is the {} of {} {}?".format(*rb.ROLES[q["relation"]], q["entity"])
            for q in qs
        ]
        if not natrel and any(s not in x for s, x in zip(stems, questions)):
            raise AssertionError("primary stem not contained in the reader question")
        qids = [be.query_ids(x) for x in questions]
        refans = ref["branches"][name]["answers"]
        if [x["query_id"] for x in refans] != [q["id"] for q in qs]:
            raise AssertionError("reference query order drift")

        def score(gen, q):
            out = {**gen, **nr.score(gen["answer"], q)} if natrel else rb.scored(gen, q, base)
            keep = ("answer", "answer_token_ids", "correct", "canonical_answer", "candidates_mentioned")
            return {x: out[x] for x in keep if x in out}

        def capture_state(sc, prefix=prefix):
            cap, start = be.teacher_force(sc, ids)
            state = rb.compose(prefix, be.rebase(rb.slice_cache(cap, start, start + k), start, p))
            del cap
            return state, start

        state0, start0 = capture_state(sc0)
        qi = []
        for j, q in enumerate(qs):
            res = score(be.generate(qids[j], state0), q)
            same = res["answer_token_ids"] == refans[j]["carry"]["answer_token_ids"]
            res["reference_parity"] = same
            gates["qi_carry_checked"] += 1
            gates["qi_carry_mismatch"] += not same
            gates["question_checked"] += 1
            gates["question_mismatch"] += refans[j]["question"] != questions[j]
            qi.append(res)
        del state0
        grid, inserted = [], []
        for i in range(len(qs)):
            sc = make_scaffold(be, row["history_text"], stems[i], variant)
            inserted.append(insertion_check(be, orig, sc, stems[i], variant))
            gates["insertion_checked"] += 1
            gates["insertion_ok"] += 1
            state, start = capture_state(sc)
            if calibrate:
                again, _ = capture_state(sc)
                same = rb.equal(again, state)
                gates["determinism_checked"] += 1
                gates["determinism_equal"] += same
                del again
            grid.append([score(be.generate(qids[j], state), q) for j, q in enumerate(qs)])
            del state
        answers = [
            {
                "query_id": q["id"],
                "question": questions[j],
                "stem": stems[j],
                "gold": q["gold"],
                "entity": q["entity"],
                "relation": q["relation"],
                "changed": q["intervention_target"],
                "fact_id": q["fact_id"],
                "carry": qi[j],
            }
            for j, q in enumerate(qs)
        ]
        branches[name] = {
            "info": {
                "P_tokens": p,
                "K": k,
                "qi_start": start0,
                "inserted_tokens": inserted,
                "branch_seconds": time.monotonic() - t0,
            },
            "answers": answers,
            "grid": grid,
        }
        del prefix
        torch.cuda.empty_cache()
    return {
        "pair_id": pair["id"],
        "memory_ids": ids,
        "variant": variant,
        "branches": branches,
        "gates": gates,
    }
