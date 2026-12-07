# Experiment guide

[Data snapshot](https://huggingface.co/datasets/yoonLM/CarryKV/tree/410ed93b600f76799d1efdfff05a6a001ef4c0b9) · [Model revisions](https://huggingface.co/datasets/yoonLM/CarryKV/blob/410ed93b600f76799d1efdfff05a6a001ef4c0b9/models.json) · [Evaluation code](reproduce.py)

## Find a result

Download the snapshot with `python fetch_data.py`. Run `python reproduce.py --table 2` to inspect one block, or `python reproduce.py --table '16,Fig3'` for query reuse. Both commands write the complete results file. Use `--data PATH` for a separate snapshot directory.

| Paper | Key in results.json | Evidence in the dataset | Generation task |
| --- | --- | --- | --- |
| Tables 1 and 9 | `1,9` | `records/controlled` | `controlled` |
| Tables 2 and 3 | `2`, `3`, `per_checkpoint` | `records/natrel`, `records/retention` | `natrel`, `retention` |
| Tables 4 and 11 | `4,11` | `records/transplant` | `transplant`, `entity-control` |
| Table 5 | `5` | `attention`, `records/heads` | `attention`, `intervention` |
| Tables 6 and 17 | `6,17` | `records/writers` | `natural`, `constrained` |
| Table 7 | `7` | Cohort sizes in `inputs` and checkpoint coverage | Input counts |
| Table 8 | `8` | `records/inventory` | `scale8`, `duplicate8` |
| Table 10 | `10` | `records/placement` | `placement`, `neutral` |
| Table 12 | `12` | `records/keys/restore.jsonl.gz` | Scored interventions |
| Table 13 | `13` | `records/ungrouped` | `ungrouped` |
| Tables 14 and 15 | `14,15` | `records/budget`, `records/controlled` | Scored selection records |
| Table 16 and Figure 3 | `16,Fig3` | `records/reuse` and Table 2 for the independent condition | `reuse`, `reuse-controlled` |
| Table 18 | `18`, `judges` | `records/writers/syntax.jsonl.gz`, `audit` | Fixed annotation labels |
| Table 19 | `19` | `records/summary` | `summary` with fixed labels for the original outputs |
| Table 20 | `20` | `records/writers/derived.jsonl.gz` | Scored derived inventories |
| Tables 21 and 22 | `21`, `22` | `records/cost` | Recorded bytes and timings |

Additional text results include `length-1k`, `length-4k`, `length-8k`, `facts16`, `quantized`, `falcon` and `triples`. The replay also covers the sentence, schema, development, control and adjacency checks. The Table 7 block gives core cohort sizes. The table's design descriptions are in the paper.

## Generation environment

The recorded inference environment used Python 3.12, PyTorch 2.8.0 with CUDA 12.8 and a specific Transformers development revision. Install [requirements-inference.txt](requirements-inference.txt) in a suitable GPU environment. The snapshot includes model identifiers and revisions. Obtain access to gated checkpoints from their providers.

```bash
python -m pip install -r requirements-inference.txt
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
data = Path("data")
name = json.loads((data / "checkpoints.json").read_text())["qwen4"]
revision = json.loads((data / "models.json").read_text())[name]["model_revision"]
snapshot_download(repo_id=name, revision=revision)
PY
python generate.py --task controlled --model qwen4 --output outputs/controlled.jsonl
python score_run.py outputs/controlled.jsonl
```

The runners load cached weights only. Change the short name in the download snippet and in the command together. Check the pinned implementation before enabling `--trust-exaone-code` for EXAONE. Use `--shard` for automatic device placement on compatible backends. The recurrent runner uses one device. Model access and use follow the [provider terms](https://huggingface.co/datasets/yoonLM/CarryKV#model-sources).

Each JSONL row contains the task, model, source index and scored record. A new output path is required. Use `--start 0 --limit 60` and `--start 60 --limit 60` to split the 120 NatRel pairs, then pass both files to `score_run.py`. It checks for duplicate pair IDs. For head interventions index zero is the first held-out pair. For memory writers it reports H0 utility. Semantic subsets require annotations for the actual generated summary.

## Reading the numbers

- A changed-answer score counts the two histories separately. Dual recovery requires both answers for one target. The controlled denominator is 800 changed answers or 400 events. NatRel has 480 answers or 240 events per checkpoint.
- The other-question grid uses all ordered pairs of distinct construction and evaluation questions. The three reuse conditions have 240, 720 and 120 dual events per checkpoint for matched, other and first-question reuse. Figure 3 and Table 16 report 87.9% changed-answer accuracy for CarryKV on other questions. The calculation rounds the mean of 87.9487179% once, after averaging across checkpoints. The JSON retains the full precision.
- Table 4 and 11 arrays contain donor matches on changed targets followed by receiver matches on unchanged targets. Table 5 ranks heads on the first 100 pairs, then evaluates interventions on the other 100. The random baseline averages three layer-matched samples.
- Table 19 pools 215 eligible model–question records. The primary and independent controlled audits use 90 and 86 questions respectively. The card provides the exact annotation instructions. Replaying labels makes no external judge calls.
- `paired.py` resamples complete source pairs 10,000 times and uses 19,999 two-sided sign flips. The last-32 tests use their original three-checkpoint and ten-checkpoint families. The query-conditioning family includes both metrics and both conditions across 13 checkpoints.
- The primary Llama Full Context count comes from the bare-history follow-up. The template-prefixed reference is preserved as `full_prefixed`. The controlled runner emits its template-based full-context comparison. Use the released records for the original bare-history and Cached Text results.

## Scope of verification

The CPU path recomputes the estimates from per-example predictions, labels, attention features and measured costs. Model generation covers the tasks listed by `generate.py --list`. Auxiliary controls, the historical key-restoration and equal-position runs, derived-inventory scoring, judge decisions and hardware timings use the recorded evidence. Timing comparisons depend on the original hardware and storage configuration.
