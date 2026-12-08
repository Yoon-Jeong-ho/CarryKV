"""Pair-level intervals and corrected tests for retention and query-conditioned reuse."""

import argparse
import json
from pathlib import Path

import numpy as np

from reproduce import ROOT, check, metrics, read, reuse, verify_files


def estimate(d, indices, signs):
    low, high = np.percentile(100 * d[indices].mean(axis=1), [2.5, 97.5])
    observed = abs(d.sum())
    null = np.abs((signs * d).sum(axis=1))
    p = (1 + int((null >= observed - 1e-12).sum())) / (len(signs) + 1)
    return dict(difference_pp=float(100 * d.mean()), interval_pp=[float(low), float(high)], p=p)


def holm(items):
    running = 0
    for i, r in enumerate(sorted(items, key=lambda r: r["p"])):
        running = max(running, min(1.0, r["p"] * (len(items) - i)))
        r["p_holm"] = running


def revision_contrasts(data):
    """Pair-level scope for Tables 10B and 16A, separate from the NatRel Holm families."""
    def load(name, n):
        rows = read(data / "records" / (name + ".jsonl.gz"))
        by_id = {p["id"]: p for p in rows}
        check(len(rows) == len(by_id) == n, "Missing or duplicate contrast pair")
        return by_id

    def compare(a, arm, b, other, seed):
        check(a.keys() == b.keys(), "Contrast pair mismatch")
        keys = sorted(a)
        for key in keys:
            for h in ("H0", "H1"):
                def targets(pair):
                    return [(q["query_id"], q["gold"], q["changed"]) for q in pair[h]]
                check(targets(a[key]) == targets(b[key]), "Contrast target mismatch")
        n = len(keys)
        idx = np.random.default_rng(seed).integers(0, n, size=(10000, n))
        signs = np.random.default_rng(seed + 1).choice((-1, 1), size=(19999, n))
        left = [metrics([a[k]], arm) for k in keys]
        right = [metrics([b[k]], other) for k in keys]
        result = {}
        for metric, den in (("changed", 4), ("dual", 2)):
            delta = np.array([(x[metric] - y[metric]) / den for x, y in zip(left, right, strict=True)])
            result[metric] = estimate(delta, idx, signs)
        return result

    base = load("length/1k", 60)
    result = {}
    for length in ("4k", "8k"):
        trial = load("length/" + length, 60)
        result[length + "_minus_1k"] = compare(trial, "carry", base, "carry", 2026112601)
    for tag in ("qwen4", "llama8"):
        rows = load("retention_controlled/" + tag, 200)
        result[tag + "_minus_last32"] = compare(rows, "carry", rows, "snapkv_head", 2026112501)
    return result


def run(data):
    n = 120
    indices = np.random.default_rng(2026112501).integers(0, n, size=(10000, n))
    signs = np.random.default_rng(2026112502).choice((-1, 1), size=(19999, n)).astype(np.int8)
    results = []

    def pairs(name):
        a = read(data / "records" / (name + ".jsonl.gz"))
        by_id = {x["id"]: x for x in a}
        check(len(a) == len(by_id) == n, "Incomplete or duplicate pairs")
        return by_id

    for f in sorted((data / "records/retention").glob("*.jsonl.gz")):
        tag = f.name.split(".")[0]
        nat, ret, grid = [pairs(path + tag) for path in ("natrel/", "retention/", "reuse/natrel/")]
        check(nat.keys() == ret.keys() == grid.keys(), "Unmatched sources")
        keys = sorted(nat)
        carry = [metrics([nat[k]], "carry") for k in keys]
        snap = [metrics([ret[k]], "snapkv_head") for k in keys]
        group = "retention_original" if tag in ("qwen4", "llama8", "qwen14") else "retention_extension"
        conditions = [(group, "carry_minus_last32", carry, snap)]
        for use in ("matched", "other"):
            aware = [reuse([grid[k]], "carry", use) for k in keys]
            conditions.append(("reuse", use + "_minus_independent", aware, carry))
        for family, contrast, a, b in conditions:
            for metric, den in [("changed", "answers"), ("dual", "events")]:
                d = np.array(
                    [x[metric] / x[den] - y[metric] / y[den] for x, y in zip(a, b, strict=True)]
                )
                results.append(
                    dict(
                        model=tag,
                        family=family,
                        contrast=contrast,
                        metric=metric,
                        **estimate(d, indices, signs),
                    )
                )
    for family, n_tests in [("retention_original", 6), ("retention_extension", 20), ("reuse", 52)]:
        tests = [x for x in results if x["family"] == family]
        check(len(tests) == n_tests, "Unexpected test family")
        holm(tests)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=Path("paired.json"))
    parser.add_argument("--controlled-output", type=Path, default=Path("controlled_contrasts.json"))
    args = parser.parse_args()
    verify_files(args.data)
    details = revision_contrasts(args.data)
    args.controlled_output.write_text(json.dumps(details, indent=2) + "\n")
    results = run(args.data)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for contrast in sorted(set(r["contrast"] for r in results)):
        for metric in ("changed", "dual"):
            group = [r for r in results if r["contrast"] == contrast and r["metric"] == metric]
            print(
                contrast,
                metric,
                sum(r["p_holm"] < 0.05 for r in group),
                "of",
                len(group),
                "significant",
            )
