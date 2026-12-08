"""Recompute CarryKV paper results on CPU from individual predictions and measurements."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from surface import predict as first_adjacent

ROOT = Path(__file__).resolve().parent
MODELS = ("qwen4", "qwen8", "llama")
ARMS = ("text", "carry", "mapping_text", "full")


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(folder):
    for line in (ROOT / "data.sha256").read_text().splitlines():
        sha, filename = line.split("  ", 1)
        path = folder / filename
        check(
            path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha,
            f"Data missing or changed: {filename}",
        )


def visible_score(answer, question):
    hits = [
        v
        for v in question["candidates"]
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", answer, re.I)
    ]
    return hits == [question["gold"]]


def changed(q):
    return q["changed"] in ("changed", True)


def metrics(pairs, arm, subset=lambda q: True):
    """Match the same target across both histories, regardless of serialization order."""
    n = right = dual = unchanged = fixed = 0
    seen = set()
    for pair in pairs:
        check(pair["id"] not in seen, "Duplicate pair")
        seen.add(pair["id"])
        a, b = [{q["query_id"]: q for q in pair[h] if subset(q)} for h in ("H0", "H1")]
        check(a.keys() == b.keys(), "Mismatched target IDs")
        for k, q in a.items():
            check(changed(q) == changed(b[k]), "Changed-target mismatch")
            x = q["arms"][arm]["correct"]
            y = b[k]["arms"][arm]["correct"]
            if changed(q):
                n += 1
                right += int(x) + int(y)
                dual += int(x and y)
            else:
                fixed += 2
                unchanged += int(x) + int(y)
    return dict(
        changed=right, answers=2 * n, dual=dual, events=n, unchanged=unchanged, unaffected=fixed
    )


def group(rows):
    pairs = {}
    for x in rows:
        pair = pairs.setdefault(x["pair_id"], {"id": x["pair_id"], "H0": [], "H1": []})
        h = x.get("history", x.get("branch"))
        pair[h].append(
            dict(
                query_id=x["query_id"],
                changed=x["changed"],
                arms={"value": {"correct": x.get("correct", x.get("own"))}},
            )
        )
    return metrics(pairs.values(), "value")


def rates(row):
    return [100 * row["changed"] / row["answers"], 100 * row["dual"] / row["events"]]


def average(rows):
    return [mean(x) for x in zip(*rows)]


def reuse(pairs, arm, condition):
    n = right = dual = 0
    for p in pairs:
        a, b = p["H0"], p["H1"]
        for j, q in enumerate(a["questions"]):
            if not changed(q):
                continue
            for i in range(4):
                if not {"matched": i == j, "other": i != j, "first": i == 0 and j != 0}[condition]:
                    continue
                x = a[arm][i][j]["correct"]
                y = b[arm][i][j]["correct"]
                n += 1
                right += int(x) + int(y)
                dual += int(x and y)
    return dict(changed=right, answers=2 * n, dual=dual, events=n)


def heads(data, tag, rows):
    labels = read(data / "attention" / (tag + ".jsonl"))
    arr = np.load(data / "attention" / (tag + ".npz"), allow_pickle=False)["gold_opposite"]
    check(arr.shape[:3] == (200, 4, 2), "Head feature shape")
    margin = arr[:, :, 0] - arr[:, :, 1]
    q = margin[:100].mean(1).mean(0)
    kv = q.reshape(q.shape[0], -1, 4).sum(-1)

    def best(x):
        return np.argsort(-x.ravel(), kind="stable")[:8]

    selected = best(kv)
    mass = kv.ravel()[selected].sum() / np.maximum(kv, 0).sum()
    feat = arr[100:].reshape(100, 4, 2, -1)[..., best(q)].sum(-1)
    score = (feat[:, :, 0] - feat[:, :, 1]).ravel()
    y = np.array([v["correct"] for r in labels[100:] for v in r["answers"]], dtype=bool)
    differences = score[y, None] - score[~y]
    auc = (differences > 0).mean() + 0.5 * (differences == 0).mean()
    check({r["id"] for r in rows} == {r["id"] for r in labels[100:]}, "Discovery leakage")

    def intervention(method):
        good = donor = 0
        for row in rows:
            intact = row["B1"][method]
            left, right = [
                {item["entity"]: item["correct"] for item in intact[h]} for h in ("H0", "H1")
            ]
            check(len(left) == 2 and left.keys() == right.keys(), "Head targets")
            good += sum(left[k] and right[k] for k in left)
            donor += sum(a["donor_following"] for values in row["B2"][method].values() for a in values)
        return [100 * good / 200, 100 * donor / 400]

    return dict(
        kv_heads=[list(map(int, divmod(i, kv.shape[1]))) for i in selected],
        positive_signal_pct=float(mass * 100),
        query_head_auc=float(auc),
        intact_dual=intervention("none")[0],
        selected=intervention("top8"),
        random=average([intervention(f"randsame8_d{i}") for i in range(3)]),
    )


def answerability(nat, records):
    expected = {
        (pid, h, q["id"]): q["intervention_target"]
        for pid, pair in nat.items() for h in ("H0", "H1") for q in pair[h]["questions"]
    }
    check(len(expected) == 960, "NatRel reader coverage")
    results = {"all": 0, "changed": 0, "unchanged": 0}
    totals = results.copy()
    for r in records:
        key = (r["pair_id"], r["history"], r["query_id"])
        check(key in expected and type(r["correct"]) is bool, "Invalid or repeated reader judgment")
        for group in ("all", expected.pop(key)):
            totals[group] += 1
            results[group] += int(r["correct"])
    check(not expected, "Incomplete reader judgments")
    return {k: {"correct": results[k], "total": totals[k]} for k in results}


def controlled_table(data, grid):
    """Join independent selectors to the same 200 pairs used for query-aware reuse."""
    inputs = {p["id"]: p for p in read(data / "inputs/controlled/B.jsonl")}
    check(len(inputs) == 200 and set(grid) == {"qwen4", "qwen8", "qwen14", "llama8"},
          "Controlled panel coverage")
    result = {}
    for model, conditions in grid.items():
        arms = ["snapkv_head_noS", "snapkv_head", "snapkv_head_fullS", "carry"]
        if model == "qwen4":
            arms.insert(0, "h2o_head")
        rows = read(data / f"records/retention_controlled/{model}.jsonl.gz")
        check(len(rows) == 200 and {r["id"] for r in rows} == inputs.keys(), "Controlled pair IDs")
        for r in rows:
            for h in ("H0", "H1"):
                qs = inputs[r["id"]][h]["questions"]
                for ans, q in zip(r[h], qs, strict=True):
                    check((ans["query_id"], ans["gold"], ans["changed"]) ==
                          (q["id"], q["gold"], q["intervention_target"]), "Controlled target mismatch")
                    check(set(ans["arms"]) == set(arms) and all(
                        type(v["correct"]) is bool for v in ans["arms"].values()
                    ), "Missing or unexpected head-wise result")
        independent = {arm: metrics(rows, arm) for arm in arms}
        row = {"independent": independent}
        for use, n in (("matched", 400), ("other", 1200)):
            row[use] = {arm: conditions[f"{arm}_{use}"] for arm in ("snap", "carry")}
            check(all((v["answers"], v["events"]) == (2*n, n) for v in row[use].values()),
                  "Controlled reuse denominator")
        row["other_dual_gain_pp"] = 100 * (row["other"]["carry"]["dual"]
                                            - row["other"]["snap"]["dual"]) / 1200
        result[model] = row
    return result


def tables(data):
    out = {}

    def rows(name):
        return read(data / "records" / (name + ".jsonl.gz"))

    def directory(name):
        return sorted(p.name.split(".")[0] for p in (data / "records" / name).glob("*.jsonl.gz"))

    def paired(name, arms):
        a = rows(name)
        return {k: metrics(a, k) for k in arms}

    controlled = {}
    for model in MODELS:
        a = rows("controlled/" + model)
        result = {arm: group(x for x in a if x["arm"] == arm) for arm in ARMS + ("cached_text",)}
        result["carry"]["opposite"] = sum(
            x["canonical_value"] == x["opposite_gold"].casefold()
            for x in a
            if x["changed"] and x["arm"] == "carry"
        )
        if model == "llama":
            result["full_prefixed"] = result["full"]
            result["full"] = paired("controlled/llama_bare", ["full"])["full"]
        controlled[model] = result
    out["1,9"] = controlled
    nat = {p["id"]: p for p in read(data / "inputs/natrel/natrel_pairs.jsonl")}
    base = {}
    retain = {}
    for m in directory("natrel"):
        pairs = rows("natrel/" + m)
        check(len(pairs) == len(nat) == 120, "NatRel coverage")
        for pair in pairs:
            for h in ["H0", "H1"]:
                for query, ans in zip(nat[pair["id"]][h]["questions"], pair[h], strict=True):
                    check(
                        ans["query_id"] == query["id"] and ans["gold"] == query["gold"],
                        "Question order",
                    )
                    for val in ans["arms"].values():
                        if "answer" in val:
                            check(
                                visible_score(val["answer"], query) == val["correct"], "NatRel rescore"
                            )
        base[m] = {arm: metrics(pairs, arm) for arm in ("text", "carry", "full")}
        if m != "qwen32":
            retain[m] = paired(
                "retention/" + m,
                ["sink_recent", "global_attn", "snapkv_head_noS", "snapkv_head", "snapkv_head_fullS"],
            )
            retain[m].update({arm: base[m][arm] for arm in ("text", "carry")})
    check(len(base) == 14 and len(retain) == 13, "Incorrect model universe")
    out["A.1"] = answerability(nat, read(data / "audit/natrel_answerability.jsonl.gz"))
    out["2"] = {arm: average([rates(v[arm]) for v in retain.values()]) for arm in retain["qwen4"]}
    out["3"] = {m: rates(v["carry"]) for m, v in base.items()}
    out["per_checkpoint"] = dict(natrel=base, retention=retain)
    for source in ["natrel", "controlled"]:
        grid = {}
        for m in directory("reuse/" + source):
            a = rows("reuse/" + source + "/" + m)
            if source == "controlled":
                ref = {p["id"]: p for p in read(data / "inputs/controlled/B.jsonl")}
                check(len(a) == len(ref) and {p["id"] for p in a} == ref.keys(), "Reuse pair IDs")
                for p in a:
                    for h in ("H0", "H1"):
                        for q, saved in zip(ref[p["id"]][h]["questions"], p[h]["questions"], strict=True):
                            check((q["id"], q["gold"], q["intervention_target"]) ==
                                  (saved["query_id"], saved["gold"], saved["changed"]), "Reuse target")
            grid[m] = {
                arm + "_" + cond: reuse(a, arm, cond)
                for arm in ("snap", "carry")
                for cond in ("matched", "other", "first")
            }
            if source == "natrel":
                check(
                    [grid[m]["carry_" + c]["events"] for c in ("matched", "other", "first")]
                    == [240, 720, 120],
                    "Query grid denominators",
                )
        out["per_checkpoint"]["reuse_" + source] = grid
        if source == "natrel":
            out["16,Fig3"] = {k: average([rates(v[k]) for v in grid.values()]) for k in grid["qwen4"]}
    out["16A"] = controlled_table(data, out["per_checkpoint"]["reuse_controlled"])
    out["16B"] = {"snap_independent": out["2"]["snapkv_head"],
                  "carry_independent": out["2"]["carry"], **out["16,Fig3"]}
    # Both directions are counted. The receiver is contextualized before intervention.
    patch = {}
    for tag in directory("transplant"):
        a = rows("transplant/" + tag)
        for fmt in sorted({x["format"] for x in a}):
            b = [x for x in a if x["format"] == fmt]
            patch[tag + "/" + fmt] = {
                k: [
                    sum(r["arms"][k]["exact_donor"] for r in b if r["changed"]),
                    sum(r["arms"][k]["exact_receiver"] for r in b if not r["changed"]),
                ]
                for k in b[0]["arms"]
            }
    out["4,11"] = patch
    out["5"] = {m: heads(data, m, rows("heads/" + m)) for m in ("qwen4", "llama8")}

    def writer_scores(items):
        ab = [
            (q["arms"]["text"]["correct"], q["arms"]["carry"]["correct"])
            for x in items
            for q in x["H0"]
        ]
        return dict(
            n=len(ab),
            text=sum(a for a, b in ab),
            carry=sum(b for a, b in ab),
            gains=sum(b and not a for a, b in ab),
            losses=sum(a and not b for a, b in ab),
        )

    writers = {}
    for tag in ["w0", "w2"]:
        a = rows("writers/" + tag)
        writers[tag] = dict(**writer_scores(a), dual=metrics(a, "carry")["dual"])
    out["6,17"] = writers
    out["7"] = {
        "controlled_pairs": len(read(data / "inputs/controlled/B.jsonl")),
        "conversation_pairs": len(nat),
        "checkpoints": len(base),
    }
    out["8"] = {tag: paired("inventory/" + tag, ["text", "carry"]) for tag in directory("inventory")}
    out["10"] = {
        tag: paired("placement/" + tag, ["text", "carry"])
        for tag in directory("placement")
        if tag != "sentences"
    }
    out["sentences"] = {
        d: sum(
            q["arms"]["carry"]["correct"]
            for p in rows("placement/sentences")
            for h in ("H0", "H1")
            for q in p[h]
            if q["direction"] == d and changed(q)
        )
        for d in ("forward", "reverse")
    }
    partial = rows("keys/restore")
    out["12"] = {
        c + "/" + k: group(x for x in partial if x["cohort"] == c and x["method"] == k)
        for c, k in sorted({(x["cohort"], x["method"]) for x in partial})
    }
    out["13"] = {m: paired("ungrouped/" + m, ["text", "carry"]) for m in MODELS}
    budget = {}
    for dataset, methods in [
        ("global", ["capture_tail_global_attention", "sink4_recent"]),
        ("role", ["role_balanced_history"]),
    ]:
        for arm in methods:
            a = rows("budget/" + dataset)
            budget[arm] = {
                "all": metrics(a, arm),
                **{
                    r: metrics(a, arm, lambda q: q["relation"] == r)
                    for r in ("project-owner", "record-identifier")
                },
            }
    a = rows("controlled/qwen4")
    budget["carry"] = {
        r: group(x for x in a if x["role"] == r and x["arm"] == "carry")
        for r in ("project-owner", "record-identifier")
    }
    out["14,15"] = budget
    out["schema"] = {s: paired("schema/" + s, ["carry"]) for s in ("A", "B")}
    out["development"] = paired(
        "budget/development", ["sink4_recent", "capture_tail_global_attention", "carry"]
    )
    syntax = {r["pair_id"] + "__" + r["query_id"]: r["label"] for r in rows("writers/syntax")}

    def subset(labels, name):
        return writer_scores(
            [
                {"H0": [q for q in x["H0"] if labels[x["id"] + "__" + q["query_id"]] == name]}
                for x in rows("writers/w0")
            ]
        )

    out["18"] = {k: subset(syntax, k) for k in sorted(set(syntax.values()))}
    labels = json.loads((data / "audit/summary_labels.json").read_text())
    independent = json.loads((data / "audit/independent_labels.json").read_text())
    counts = [Counter(x[k] for x in labels.values()) for k in ["judge1", "judge2"]]
    p = sum(x["judge1"] == x["judge2"] for x in labels.values()) / len(labels)
    chance = sum(counts[0][k] * counts[1][k] for k in counts[0]) / len(labels) ** 2
    unbound = "LITERALS_UNBOUND"
    out["judges"] = dict(
        agreement=p,
        kappa=(p - chance) / (1 - chance),
        primary=subset({k: v["label"] for k, v in labels.items()}, unbound),
        independent=subset(independent, unbound),
    )
    summary = {}
    for m in directory("summary"):
        a = [q for x in rows("summary/" + m) for q in x["answers"] if q["label"] == unbound]
        if a:
            summary[m] = dict(
                n=len(a), **{k: sum(q["arms"][k]["correct"] for q in a) for k in a[0]["arms"]}
            )
    out["19"] = {k: sum(x[k] for x in summary.values()) for k in next(iter(summary.values()))}
    out["per_checkpoint"]["summary"] = summary
    out["20"] = paired("writers/derived", ["carry", "text", "cached_text"])
    fp = rows("cost/footprint")
    out["21"] = {
        m: {
            k: median(r[k] for r in fp if r["model"] == m)
            for k in [
                "S_tokens",
                "S_utf8_bytes",
                "logical_S_only_KV_bytes",
                "dedicated_saved_cache_file_bytes",
            ]
        }
        for m in MODELS
    }
    cost = {}
    for tag in ("resident", "storage"):
        a = rows("cost/" + tag)
        for m in MODELS:
            for w in (False, True):
                b = [x for x in a if x["model_code"] == m and x["writer"] == w]
                if not b:
                    continue
                key = (
                    ("source_start_session_seconds" if w else "post_S_session_seconds")
                    if tag == "resident"
                    else "pipeline_wall_seconds"
                )
                cost[tag + "/" + m + ("/summary" if w else "")] = {
                    arm: mean(x[key] for x in b if x["arm"] == arm)
                    for arm in sorted({x["arm"] for x in b})
                }
    out["22"] = cost
    adj = rows("writers/adjacency")
    out["adjacency"] = dict(
        first=sum(
            first_adjacent(x["memory"], x["question"], x["entity"], x["relation"])
            == x["gold"].casefold()
            for x in adj
        ),
        carry=sum(x["correct"] for x in adj),
    )
    out["controls"] = {
        m: {
            k: sum(x["H0"][0]["arms"][k]["correct"] for x in rows("controls/" + m))
            for k in ARMS + ("cached_text",)
        }
        for m in MODELS
    }
    out["length"] = {k: paired("length/" + k, ["carry", "text"]) for k in directory("length")}
    out["10B"] = {key: {arm: rates(scores) for arm, scores in out["length"][key].items()}
                  for key in ("1k", "4k", "8k", "facts16")}
    out["quantization"] = paired("keys/quantized", ["carry", "carry_q8"])
    out["recurrent"] = paired("recurrent/falcon", ["text", "carry_state"])
    out["triples"] = {
        m: writer_scores([{"H0": x["answers"]} for x in rows("triples/" + m)])
        for m in directory("triples")
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--table", help="Also print one result block, e.g. 2, 5 or 16,Fig3")
    args = parser.parse_args()
    verify_files(args.data)
    result = tables(args.data)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.table:
        print(json.dumps(result[args.table], indent=2))
    else:
        print("Table 1 · dual events out of 400")
        for model, counts in result["1,9"].items():
            print(" ", model, counts["carry"]["dual"])
        print("Table 2 · mean changed / dual (%)")
        for arm, values in result["2"].items():
            print(f"  {arm:<24} {values[0]:6.2f}  {values[1]:6.2f}")
        print("Figure 3 · dual recovery on other questions (%)")
        for arm in ("snap", "carry"):
            print(" ", arm, round(result["16,Fig3"][arm + "_other"][1], 1))
    print("All results written to", args.output)


if __name__ == "__main__":
    main()
