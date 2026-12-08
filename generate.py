"""Generate predictions for a single paper condition using a pinned checkpoint."""

import argparse
import json
import sys
from pathlib import Path

from reproduce import ROOT, check, read, verify_files

sys.path.insert(0, str(ROOT / "native"))
B = "controlled/B"
N = "natrel/natrel_pairs"
PRIMARY = ("qwen4", "qwen8", "llama8")
HEADS = ("qwen4", "llama8")
Q = ("qwen4",)
RETENTION = (
    "text",
    "carry",
    "sink_recent",
    "global_attn",
    "snapkv_head",
    "snapkv_head_fullS",
    "snapkv_head_noS",
)


def registry(folder):
    def tags(key):
        return tuple(
            sorted(p.name.split(".")[0] for p in (folder / "records" / key).glob("*.jsonl.gz"))
        )

    tasks = {
        "controlled": (B, PRIMARY),
        "ungrouped": (B, PRIMARY),
        "quantized": (B, Q),
        "natural": ("controlled/A", Q),
        "constrained": ("controlled/A", Q),
        "natrel": (N, tags("natrel")),
        "retention": (N, tags("retention")),
        "retention-controlled": (B, tags("retention_controlled")),
        "reuse": (N, tags("reuse/natrel")),
        "reuse-controlled": (B, tags("reuse/controlled")),
        "summary": (N, tags("summary")),
        "triples": (N, tags("triples")),
        "attention": (B, HEADS),
        "intervention": (B, HEADS),
        "falcon": (B, ("falcon",)),
        "facts16": ("facts16/two_role16_100", Q),
        "transplant": ("transplant/{patch}", HEADS),
        "entity-control": ("transplant/entities", Q),
        "scale8": ("inventory/{patch}_scale8", PRIMARY),
        "duplicate8": ("inventory/{patch}_duplicate8", PRIMARY),
        "placement": ("placement/pairs", HEADS),
        "neutral": ("placement/neutral", Q),
    }
    for size in ("1k", "4k", "8k"):
        tasks["length-" + size] = ("length/two_role8_" + size + "_60", Q)
    return tasks


def inputs(folder, task, model):
    key, models = registry(folder)[task]
    check(model in models, f"{task} supports {models}")
    key = key.format(patch="llama" if model == "llama8" else model)
    pairs = read(folder / "inputs" / (key + ".jsonl"))
    if task == "intervention":
        pairs = pairs[100:]
    if task == "falcon":
        pairs = pairs[:100]
    return pairs


def select_heads(folder, model):
    import numpy as np
    from head_selection import HSEED, draw_random

    # Discovery is restricted to the first hundred pairs.
    a = np.load(folder / "attention" / (model + ".npz"), allow_pickle=False)["gold_opposite"][:100]
    m = (a[:, :, 0] - a[:, :, 1]).mean(1).mean(0)
    kv = m.reshape(m.shape[0], -1, 4).sum(-1)
    layers, groups = kv.shape
    ranked = [[int(i // groups), int(i % groups)] for i in np.argsort(-kv.ravel(), kind="stable")]
    result = {"top8": sorted(ranked[:8])}
    rng = np.random.default_rng(HSEED)
    # Advance the recorded draw stream to the layer-matched eight-head controls.
    for k in (2, 4, 8):
        for draw in range(3):
            random, _ = draw_random(ranked[:k], layers, groups, rng, k)
            if k == 8:
                result[f"randsame8_d{draw}"] = random
    saved = json.loads((folder / "attention" / (model + "_selection.json")).read_text())
    check(result == saved["conditions"], "Head selection differs from the frozen conditions")
    return result


def backend(args):
    import attention_adapters as adapters
    import core as rb
    import model_adapters
    import recurrent

    name = json.loads((args.data / "checkpoints.json").read_text())[args.model]
    revision = json.loads((args.data / "models.json").read_text())[name]["model_revision"]
    if args.model == "falcon":
        check(name == recurrent.MODEL and revision == recurrent.REVISION, "Falcon revision")
        return recurrent.load()
    if name.startswith("LGAI-EXAONE/") and not args.trust_exaone_code:
        raise ValueError("Review the pinned EXAONE model code before enabling --trust-exaone-code.")
    check({**rb.PINNED, **model_adapters.ADD_PINNED}[name] == revision, "Checkpoint mismatch")
    if args.task in ("retention", "retention-controlled", "reuse", "reuse-controlled", "summary"):
        adapters.install()
        loader = rb.load_backend
    else:
        loader = model_adapters.load_any
    be, rev = loader(name, revision, "auto" if args.shard else None)
    check(rev == revision, "Model revision changed")
    return be


def generate(be, pair, args):
    import controlled
    import controlled_writer
    import core as rb
    import interventions
    import natrel
    import natrel_retention
    import recurrent
    import reuse_carrykv as qa
    import reuse_snapkv as snap
    import summary_retention
    import summary_writer
    import triple_writer

    task, base = args.task, rb.base_config()
    if task in ("transplant", "entity-control", "scale8", "duplicate8", "placement", "neutral"):
        from inventory import evaluate

        return evaluate(be, pair, task, args.model)
    if task == "natrel":
        return natrel.run_pair(be, pair)
    if task == "retention-controlled":
        from controlled_retention import run_pair

        return run_pair(be, pair, base)
    if task == "retention":
        return natrel_retention.run_pair(be, pair, RETENTION, None, False)
    if task in ("reuse", "reuse-controlled"):
        cohort = "natrel" if task == "reuse" else "main"
        grid = snap.run_pair(be, pair, cohort, None, False, base)
        other = qa.run_pair(be, pair, cohort, grid, False, base, "before")
        check(other["gates"]["qi_carry_mismatch"] == 0, "Independent cache parity failed")
        return {"pair_id": pair["id"], "snap": grid, "carry": other}
    if task == "summary":
        reference = summary_writer.run_pair(be, pair)
        return summary_retention.run_pair(be, pair, reference, False)
    if task == "triples":
        return triple_writer.run_pair(be, pair, "triples")
    if task == "attention":
        import numpy as np

        result, a = interventions.run_attn_pair(be, pair, base, "R0", None)
        margins = np.stack(
            [
                a[i, j, 1, :2]
                for i, h in enumerate(["H0", "H1"])
                for j, q in enumerate(pair[h]["questions"])
                if q["intervention_target"] == "changed"
            ]
        )
        result["gold_opposite"] = margins.tolist()
        return result
    if task == "intervention":
        return interventions.run_causal_pair(be, pair, base, "R0", args.heads, ("B1", "B2"))
    if task == "falcon":
        return recurrent.run_pair(be, pair, base, "R0", ("text", "carry_state"))
    if task in ("natural", "constrained"):
        return controlled_writer.run_pair(
            be, pair, base, "R0", writer="w0" if task == "natural" else "w2"
        )
    memory = None
    arms = ("text", "carry")
    if task == "controlled":
        arms += ("mapping_text", "full")
    if task == "quantized":
        arms = ("carry", "carry_q8")
    if task == "ungrouped":
        from carrykv.extra_memory_writer import untyped_inventory_text

        memory = untyped_inventory_text(rb.source_role_sets(pair["H0"]))
    return controlled.run_pair(be, pair, base, "R0", arms, memory=memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--shard", action="store_true", help="Set device_map=auto")
    parser.add_argument("--trust-exaone-code", action="store_true")
    args = parser.parse_args()
    verify_files(args.data)
    tasks = registry(args.data)
    if args.list:
        for task, (_, models) in tasks.items():
            print(f"{task:18} {', '.join(models)}")
        return
    if args.task not in tasks:
        parser.error("Choose a paper task from --list")
    pairs = inputs(args.data, args.task, args.model)
    stop = len(pairs) if args.limit is None else args.start + args.limit
    check(0 <= args.start < stop <= len(pairs), "Invalid pair range")
    pairs = pairs[args.start : stop]
    if args.task == "intervention":
        args.heads = select_heads(args.data, args.model)
    print(args.task, args.model, len(pairs), "pairs", flush=True)
    if args.check_inputs:
        return
    if not args.output or args.output.exists():
        parser.error("Provide a new --output path to avoid overwriting existing predictions")
    import torch

    be = backend(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as file, torch.inference_mode():
        for i, pair in enumerate(pairs, args.start):
            row = generate(be, pair, args)
            json.dump(
                dict(task=args.task, model=args.model, index=i, record=row),
                file,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            print(i, pair.get("id", pair.get("pair_id")), flush=True)


if __name__ == "__main__":
    main()
