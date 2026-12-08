# NatRel construction and verification

The 120 pairs use four people and two relations per conversation. Each of four Claude Sonnet instances received 30 scenarios with a theme, names and eight facts in mention order. The planned value swap was withheld. The [writing instructions](https://huggingface.co/datasets/yoonLM/CarryKV/blob/main/audit/natrel_writing.md) reconstruct the protocol. The [writer inputs](https://huggingface.co/datasets/yoonLM/CarryKV/tree/main/inputs/natrel/specs) are the original files.

## Rebuild the paper inputs

```bash
python fetch_data.py
python build_natrel.py
python reproduce.py --table A.1
```

The second command uses the standard library and the archived H0 dialogue texts. It makes no model calls. To save the verified JSONL, pass `--output rebuilt.jsonl` with a new filename. Use `--data PATH` if you downloaded the dataset elsewhere.

1. [build_natrel.py](build_natrel.py) regenerates the assignments, mention order, themes and swaps using seed `2026112511`. It compares the swap-blind fields with all four writer files.
2. The original validator checks H0 for turn structure, length, value counts, names in value-bearing sentences, extra pool values and lists. Writers revised flagged conversations. All 120 passed before evaluation.
3. The builder exchanges two values within one relation to form H1. It generates the shared sorted inventory and history-specific mappings, then asks about both changed facts and one unchanged fact per relation. Seed `2026112512` selects the unchanged facts.
4. The complete reconstructed file must match `inputs/natrel/natrel_pairs.jsonl` byte for byte. The archived H0 texts fix the free-form writing step.

## Independent checks

The full-history reader saw one dialogue and one question at a time. The saved flags yield 958/960 correct overall and 480/480 for changed questions. [Reader prompt and scoring](https://huggingface.co/datasets/yoonLM/CarryKV/blob/main/audit/natrel_reader.json)

For the summary audit, judges saw the summary and target fields without the dialogue or reader answer. The [audit directory](https://huggingface.co/datasets/yoonLM/CarryKV/tree/main/audit) contains separate instructions and 24 controls each for Natural Summary and NatRel. The controls include the expected group and both judges’ categories. `judge_config.json` records the available model identifiers, artifact dates and request settings. The per-checkpoint NatRel labels accompany predictions in `records/summary/`.
