# Same Text, Different Bindings: Relational Memory in Contextualized KV States

**Conference** `-`

[Paper (arXiv:2612.12618)](https://arxiv.org/abs/2612.12618) · [Dataset](https://huggingface.co/datasets/yoonLM/CarryKV) · [Experiment guide](EXPERIMENTS.md) · [Model sources](https://huggingface.co/datasets/yoonLM/CarryKV#model-sources) · [Citation](#citation)

Can a model answer the same question differently when the visible memory is identical? CarryKV keeps the memory tokens’ contextualized keys and values, evicts the source history, and attaches the retained states to a fresh prefix.

We test this with pairs of histories in which two assignments change. **Dual recovery** counts a target only when the model answers correctly under both histories.

## Main results

| Controlled inventory | Fresh Text | CarryKV |
| --- | ---: | ---: |
| Qwen3-4B | 0 / 400 | **216 / 400** |
| Qwen3-8B | 0 / 400 | **262 / 400** |
| Llama-3.1-8B Instruct | 0 / 400 | **289 / 400** |

On [NatRel](NATREL.md), we also evaluate whether a cache built with one question can answer another. Each entry below is mean dual recovery over 13 checkpoints.

| Cache construction and evaluation | SnapKV | CarryKV |
| --- | ---: | ---: |
| Query-independent, last 32 memory tokens for SnapKV | 34.6% | **80.3%** |
| Same question | **95.4%** | 92.3% |
| Different question | 19.2% | **81.4%** |
| First question, then subsequent questions | 26.0% | **81.7%** |

On the 200 controlled pairs, reusing the cache for a different question gives CarryKV a **37.5–57.0 percentage point** advantage in dual recovery over query-aware SnapKV across four checkpoints. [Table 16A](EXPERIMENTS.md#controlled-retention-and-question-reuse) separates this comparison from capture without a question and evaluation on the original question.

## Reproduce results on CPU

Use Python 3.10 or later. The downloader reads a fixed dataset revision and checks every file against [data.sha256](data.sha256).

```bash
git clone https://github.com/Yoon-Jeong-ho/CarryKV.git
cd CarryKV
python -m pip install -r requirements.txt
python fetch_data.py
python reproduce.py --table 16A
python paired.py
python -m unittest -v
```

`results.json` contains the measurements grouped by paper table, plus per-checkpoint counts. `paired.json` contains source-pair bootstrap intervals, sign-flip tests and Holm-adjusted probabilities. `controlled_contrasts.json` contains the length and controlled last-32 comparisons. These commands operate on released predictions and measurements without loading model weights.

## Run a checkpoint

The [experiment guide](EXPERIMENTS.md) lists model access, the inference environment and the mapping from paper results to commands. To inspect available combinations and check the first input without loading a model, run

```bash
python generate.py --list
python generate.py --task natrel --model qwen4 --limit 1 --check-inputs
```

With the pinned checkpoint in the local Hugging Face cache, generate and score one pair.

```bash
python generate.py --task natrel --model qwen4 --limit 1 --output outputs/example.jsonl
python score_run.py outputs/example.jsonl
```

## Repository layout

| Path | Contents |
| --- | --- |
| [carrykv/](carrykv/) | Cache slicing, positional rebasing, restart construction, writers and scoring |
| [native/](native/) | Model adapters, selection rules, generation and causal interventions |
| [generate.py](generate.py) · [score_run.py](score_run.py) | Run individual conditions and score new predictions |
| [reproduce.py](reproduce.py) · [paired.py](paired.py) | Recompute paper estimates and paired tests |
| [test_reproduction.py](test_reproduction.py) | Check counts, disjoint splits, model coverage and selected heads |

## License

The code is available under the [MIT License](LICENSE). Author-created scenarios, questions and answer keys are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset terms](https://huggingface.co/datasets/yoonLM/CarryKV/blob/main/LICENSE.md) for the scope of the input license and the terms for model outputs.

## Citation

```bibtex
@misc{yoon2026carrykv,
  title         = {Same Text, Different Bindings: Relational Memory in Contextualized {KV} States},
  author        = {Yoon, Jeongho and Lim, Heuiseok},
  year          = {2026},
  eprint        = {2612.12618},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.12618},
  url           = {https://arxiv.org/abs/2612.12618}
}
```
