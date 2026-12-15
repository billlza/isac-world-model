"""用逐路配对结果独立重算名单改选的实收与探索性区间。"""

import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class ArchivedExperiment(unittest.TestCase):
    def test_replay(self):
        for group, start in (("primary", 720001), ("additional", 60000001)):
            with self.subTest(group=group):
                loc = HERE.parent / "results" / "candidate" / group
                with (loc / "paired.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                saved = json.loads((loc / "summary.json").read_text())
                design = json.loads((loc / "design.json").read_text())
                self.assertEqual(design["split"], group)
                self.assertEqual(saved["split"], group)
                self.assertEqual(saved["roads"], 128)
                self.assertEqual(saved["wide_tests"], 4096)
                self.assertEqual([int(x["road"]) for x in rows], list(range(start, start + 128)))
                self.assertEqual(design["roads"], [int(x["road"]) for x in rows])
                for name in ("run_pair.py", "roster.py"):
                    content = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
                    self.assertEqual(design["version"][name], hashlib.sha256(content).hexdigest())

                def series(k):
                    return np.array([float(row[k]) for row in rows])

                for arm in ("guarded", "roster"):
                    for key, value in saved[arm].items():
                        if key == "pct":
                            self.assertAlmostEqual(value, 100 * saved[arm]["miss"] / 4096)
                            continue
                        x = series(arm + "_" + key)
                        self.assertTrue(np.isfinite(x).all() and (x >= 0).all())
                        if key == "peak_ms":
                            self.assertAlmostEqual(value, x.max())
                            np.testing.assert_array_equal(x > 50, series(arm + "_late") > 0)
                        elif key in {"weak", "total", "reserved"}:
                            self.assertAlmostEqual(value, x.mean())
                        else:
                            self.assertTrue(np.equal(x, np.floor(x)).all())
                            self.assertEqual(value, x.sum())
                for prefix, metric in (("", "miss"), ("all_", "all_miss"), ("windows_", "A")):
                    diff = series("guarded_" + metric) - series("roster_" + metric)
                    if prefix == "windows_":
                        diff += series("guarded_B") - series("roster_B")
                    np.testing.assert_array_equal(diff, series(prefix + "saved") - series(prefix + "lost"))
                    for outcome in ("saved", "lost"):
                        key = prefix + outcome
                        self.assertEqual(saved[key], series(key).sum())
                        if prefix == "":
                            self.assertEqual(saved[key], sum(saved[key + "_by_user"]))
                delta = (series("roster_miss") - series("guarded_miss")) * (100 / 32)
                self.assertAlmostEqual(saved["change_pp"], delta.mean())
                rng = np.random.default_rng(715297)
                resampled = rng.choice(delta, (5000, len(rows)), replace=True).mean(axis=1)
                np.testing.assert_allclose(
                    saved["exploratory_road_bootstrap_95_pp"], np.percentile(resampled, [2.5, 97.5])
                )

    def test_separate_repeated_window(self):
        # 同一路重跑十次，不能当成十条新路摊薄首次违约。
        source = HERE.parent / "results/candidate/window_replay.csv"
        with source.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 22)
        self.assertEqual(
            {(int(r["replay"]), r["method"]) for r in rows},
            {(i, m) for i in range(11) for m in ("guarded", "roster")},
        )
        for r in rows:
            self.assertEqual(int(r["road"]), 60000125)
            self.assertEqual(int(r["roster_changes"]), 0)
            paid = sum(float(r[f"tenant_B_f{k}"]) for k in range(3, 7))
            self.assertAlmostEqual(paid, float(r["tenant_B_sum"]))
            original_event = int(r["replay"]) == 0 and r["method"] == "roster"
            self.assertEqual(paid < 1920, original_event)
            self.assertEqual(int(r["standby_f6"]), int(original_event))
            self.assertEqual(int(r["violations_B"]), int(original_event))
