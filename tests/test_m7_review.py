"""Independent counts for the three published runs. No local experiment DB required."""

import io
import json
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

from polybench import release
from results.m6.summary import render


class PublicationTest(unittest.TestCase):
    def check_ratio(self, metric, n, d):
        self.assertEqual((metric["numerator"], metric["denominator"]), (n, d))
        self.assertEqual(metric["value"], n / d if d else None)

    def check_groups(self, groups, item, rate, coverage):
        valid = same = 0
        for group in groups:
            if all(r["status"] == "parsed" for r in group):
                valid += 1
                same += len({r["answer_class"] for r in group}) == 1
        self.check_ratio(item[rate], same, valid)
        self.check_ratio(item[coverage], valid, len(groups))

    def test_published_counts(self):
        for path, rounds in [("demo.json", 2), ("results/m6/small.json", 3), ("results/m6/qwen.json", 3)]:
            with self.subTest(path=path):
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                stats = release.replay(data)
                batches, samples, groups = defaultdict(list), defaultdict(list), defaultdict(list)
                controls, tests = {}, defaultdict(list)
                for i, row in enumerate(data["rows"], 1):
                    n, mode, q = row["round_no"], row["mode"], row["question_id"]
                    src, dst = row["input_language"], row["target_language"]
                    arm = "base" if mode == "base" else ("control" if src == dst else "treatment")
                    batches[n, mode, arm].append(row)
                    samples[mode, arm, q, src, dst].append(row)
                    if mode == "base":
                        groups[n, q].append(row)
                    elif arm == "control":
                        controls[n, mode, q, src] = i
                    else:
                        tests[n, mode].append(((n, mode, q, src if mode == "switch" else dst), i))
                self.assertEqual(len(batches), 5 * rounds)
                self.assertEqual(len(groups), 40 * rounds)
                self.assertEqual(len(samples), 184)
                self.assertTrue(all(len(g) == rounds for g in samples.values()))
                self.assertTrue(all(len(g) == 4 for g in groups.values()))
                self.assertEqual(len(stats["rounds"]), len(batches))
                for item in stats["rounds"]:
                    n, mode, arm = item["round_no"], item["mode"], item["arm"]
                    batch = batches[n, mode, arm]
                    ok = [r for r in batch if r["status"] in ("parsed", "unparseable")]
                    self.assertEqual(len(batch), 160 if mode == "base" else
                                     12 if (mode, arm) == ("switch", "treatment") else 4)
                    self.check_ratio(item["coverage"], len(ok), len(batch))
                    self.check_ratio(item["accuracy"], sum(r["correct"] for r in ok), len(ok))
                    self.check_ratio(item["compliance"], sum(r["compliant"] for r in ok), len(ok))
                    times = [r["elapsed_ms"] for r in ok if r["elapsed_ms"] is not None]
                    self.check_ratio(item["latency_ms"], sum(times), len(times))
                    self.assertEqual(item["failed"], len(batch) - len(ok))
                    self.assertEqual(item["retries"], 0)
                    self.assertEqual(item["pending"], 0)
                    if mode == "base":
                        self.check_groups([g for (k, q), g in groups.items() if k == n],
                                          item, "consistency", "group_coverage")
                self.assertEqual(len(stats["comparisons"]), 2 * rounds)
                for item in stats["comparisons"]:
                    pairs = [(controls[key], i) for key, i in tests[item["round_no"], item["mode"]]]
                    self.assertEqual(pairs, [(p["control"], p["treatment"]) for p in item["pairs"]])
                    records = [[data["rows"][i - 1] for i in pair] for pair in pairs]
                    self.check_groups(records, item, "agreement", "pair_coverage")
                self.assertEqual(len(stats["repeats"]), 5)
                for item in stats["repeats"]:
                    series = [g for k, g in samples.items() if k[:2] == (item["mode"], item["arm"])]
                    self.check_groups(series, item, "stability", "repeat_coverage")

    def test_tables_match(self):
        folder = Path("results/m6")
        out = io.StringIO()
        with redirect_stdout(out):
            print("# 三轮实测明细")
            for name in ("small.json", "qwen.json"):
                render(folder / name)
        self.assertEqual(out.getvalue(), (folder / "tables.md").read_text(encoding="utf-8"))
