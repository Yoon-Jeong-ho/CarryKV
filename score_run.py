"""Compute paired metrics from newly generated JSONL files, including disjoint shards."""
import argparse
import json
from pathlib import Path

from reproduce import check, metrics, rates, read, reuse


def score(rows):
    check(bool(rows), "No records")
    task, model = rows[0]["task"], rows[0]["model"]
    check(all((x["task"], x["model"]) == (task, model) for x in rows), "Mixed tasks or checkpoints")
    records = [x["record"] for x in rows]
    check(len({r["pair_id"] for r in records}) == len(records), "Duplicate pairs across shards")
    result = {"task": task, "model": model, "pairs": len(records)}
    if task in ("reuse", "reuse-controlled"):
        grid = []
        for item in records:
            pair = {"id": item["pair_id"]}
            for h in ("H0", "H1"):
                pair[h] = {"questions": item["carry"]["branches"][h]["answers"]}
                for arm in ("snap", "carry"):
                    pair[h][arm] = item[arm]["branches"][h]["grid"]
            grid.append(pair)
        counts = {arm + "_" + use: reuse(grid, arm, use) for arm in ("snap", "carry")
                  for use in ("matched", "other", "first")}
    elif task in ("controlled", "ungrouped", "natrel", "retention", "retention-controlled", "falcon", "quantized",
                  "length-1k", "length-4k", "length-8k", "facts16", "attention"):
        pairs = [{"id": r["pair_id"], **{h: r["branches"][h]["answers"] for h in ("H0", "H1")}}
                 for r in records]
        counts = {arm: metrics(pairs, arm) for arm in pairs[0]["H0"][0]["arms"]}
    elif task in ("natural", "constrained", "triples", "summary"):
        answers = [q for r in records for q in r["answers"]]
        result["H0_answers"] = len(answers)
        result["H0_correct"] = {arm: sum(q["arms"][arm]["correct"] for q in answers)
                                for arm in ("text", "carry")}
        return result
    elif task == "intervention":
        result["conditions"] = {}
        for name in records[0]["B1"]:
            dual = donor = 0
            for r in records:
                left, right = [{q["entity"]: q["correct"] for q in r["B1"][name][h]
                                if q["changed"] == "changed"} for h in ("H0", "H1")]
                check(left.keys() == right.keys() and len(left) == 2, "Head intervention targets")
                dual += sum(left[k] and right[k] for k in left)
                donor += sum(q["donor_following"] for cases in r["B2"][name].values() for q in cases)
            result["conditions"][name] = {"dual": dual, "events": 2*len(records),
                                          "donor": donor, "directions": 4*len(records)}
        return result
    else:
        result["conditions"] = {}
        for name in records[0]["conditions"]:
            answers = [q for r in records for q in r["conditions"][name] if q["changed"]]
            scores = {"changed_answers": len(answers)}
            for arm in answers[0]["arms"]:
                scores[arm] = {k: sum(q["arms"][arm][k] for q in answers)
                               for k in ("correct", "exact_donor")}
            result["conditions"][name] = scores
        return result
    result["counts"] = counts
    result["changed_and_dual_pct"] = {k: rates(x) for k, x in counts.items() if x["events"]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(score([r for file in args.files for r in read(file)]), indent=2))
