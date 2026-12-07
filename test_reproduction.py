"""Regression checks against the paper's integer counts, unit definitions and splits."""

import json
import os
import unittest
from pathlib import Path

from generate import inputs, registry, select_heads
from paired import run
from reproduce import ROOT, read, tables, verify_files

DATA = Path(os.environ.get("CARRYKV_DATA", ROOT / "data"))


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_files(DATA)
        cls.t = tables(DATA)

    def test_registry(self):
        all_models = json.loads((DATA / "checkpoints.json").read_text())
        configs = json.loads((DATA / "models.json").read_text())
        self.assertEqual(set(all_models.values()), set(configs))
        for task, (_, tags) in registry(DATA).items():
            self.assertTrue(tags)
            for tag in tags:
                self.assertIn(tag, all_models)
                self.assertTrue(inputs(DATA, task, tag))

    def test_controlled(self):
        for tag, changed, dual in [("qwen4", 585, 216), ("qwen8", 635, 262), ("llama", 668, 289)]:
            scores = self.t["1,9"][tag]
            self.assertEqual(scores["carry"]["changed"], changed)
            self.assertEqual(scores["carry"]["dual"], dual)
            self.assertEqual(scores["carry"]["events"], 400)
            self.assertEqual(scores["text"]["dual"], 0)
            self.assertEqual(scores["cached_text"]["dual"], 0)
        self.assertEqual(self.t["1,9"]["llama"]["full"]["dual"], 399)

    def test_natrel(self):
        self.assertEqual(len(self.t["3"]), 14)
        self.assertEqual(len(self.t["per_checkpoint"]["retention"]), 13)
        self.assertAlmostEqual(self.t["2"]["carry"][1], 80.2564102564)
        self.assertAlmostEqual(self.t["2"]["snapkv_head_fullS"][1], 39.9358974359)
        self.assertAlmostEqual(self.t["16,Fig3"]["snap_other"][1], 19.1880341880)
        self.assertAlmostEqual(self.t["16,Fig3"]["carry_other"][1], 81.4209401709)
        self.assertEqual(len(self.t["per_checkpoint"]["reuse_controlled"]), 4)

    def test_interventions(self):
        for tag, method, expected in [
            ("qwen4/standard", "value", [125, 120, 5]),
            ("llama/entities_then_values", "swapped_values", [221, 208, 4]),
        ]:
            scores = self.t["4,11"][tag]
            self.assertEqual([scores[method + x][0] for x in ("", "_k_only", "_v_only")], expected)
        for tag in ["qwen4", "llama8"]:
            self.assertEqual(sorted(self.t["5"][tag]["kv_heads"]), select_heads(DATA, tag)["top8"])
            cases = inputs(DATA, "intervention", tag)
            self.assertEqual(len(cases), 100)
            self.assertEqual(
                [r["id"] for r in cases],
                [r["id"] for r in read(DATA / "attention" / (tag + ".jsonl"))[100:]],
            )

    def test_writer(self):
        for tag, expected in [("w0", (629, 687)), ("w2", (229, 427))]:
            r = self.t["6,17"][tag]
            self.assertEqual((r["text"], r["carry"]), expected)
        self.assertEqual(self.t["judges"]["primary"]["n"], 90)
        self.assertEqual(self.t["judges"]["independent"]["n"], 86)
        self.assertEqual(self.t["adjacency"], {"first": 99, "carry": 98})
        self.assertEqual(len(self.t["per_checkpoint"]["summary"]), 11)
        self.assertEqual([self.t["19"][k] for k in ("n", "text", "carry")], [215, 78, 154])
        self.assertEqual(self.t["20"]["carry"]["dual"], 96)

    def test_diagnostics(self):
        self.assertEqual(self.t["sentences"], dict(forward=399, reverse=396))
        self.assertEqual(self.t["quantization"]["carry_q8"]["dual"], 219)
        self.assertEqual(self.t["recurrent"]["carry_state"]["dual"], 115)
        self.assertEqual(self.t["21"]["qwen4"]["logical_S_only_KV_bytes"], 6782976)
        self.assertAlmostEqual(self.t["22"]["storage/llama"]["carry"], 1.9434, places=4)

    def test_scoring_new_predictions(self):
        from score_run import score

        def rows(path):
            return read(DATA / "records" / (path + "/qwen4.jsonl.gz"))

        batch = []
        for p in rows("natrel"):
            branches = {h: {"answers": p[h]} for h in ("H0", "H1")}
            batch.append(dict(task="natrel", model="qwen4", record=dict(pair_id=p["id"], branches=branches)))
        self.assertEqual(score(batch)["changed_and_dual_pct"]["carry"], self.t["3"]["qwen4"])
        with self.assertRaises(ValueError):
            score(batch + batch[:1])

        batch = []
        for p in rows("reuse/natrel"):
            record = {"pair_id": p["id"]}
            for arm in ("carry", "snap"):
                branches = {h: {"answers": p[h]["questions"], "grid": p[h][arm]} for h in ("H0", "H1")}
                record[arm] = {"branches": branches}
            batch.append(dict(task="reuse", model="qwen4", record=record))
        self.assertEqual(score(batch)["counts"], self.t["per_checkpoint"]["reuse_natrel"]["qwen4"])

        batch = [dict(task="intervention", model="qwen4", record=dict(pair_id=p["id"], **p))
                 for p in rows("heads")]
        result = score(batch)["conditions"]["top8"]
        self.assertEqual((result["dual"], result["donor"]), (35, 225))

    def test_pair_statistics(self):
        results = run(DATA)
        for contrast, n in [("carry_minus_last32", 13), ("matched_minus_independent", 10)]:
            for metric in ("changed", "dual"):
                wins = [
                    x
                    for x in results
                    if x["contrast"] == contrast
                    and x["metric"] == metric
                    and x["p_holm"] < 0.05
                    and x["difference_pp"] > 0
                ]
                self.assertEqual(len(wins), n)


if __name__ == "__main__":
    unittest.main()
