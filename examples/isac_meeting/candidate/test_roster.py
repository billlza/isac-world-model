"""Portable tests. The empirical experiment requires the separate research archive."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roster


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.past = np.full((4, 8), 300.)
        self.bands = np.full(4, 200.)
        self.q = np.zeros((3, 9))
        self.q[:, 0] = [10, 7, 8]
        self.q[:, 1:7] = 1.6
        self.q[1, 7] = 1.6
        self.q[2, 8] = 1.6
        self.risks = np.full((3, 2), 10000)
        self.dual = np.array([1, 3, 3])

    def rank(self):
        return roster.rank_roster(self.q, self.past, self.bands, self.risks, self.dual, 0).tolist()

    def test_debt_precedes_score_then_fewer_copies(self):
        self.assertEqual(self.rank(), [2, 1])
        self.past[-1, 6] = 299
        self.assertEqual(self.rank(), [1, 2])
        self.bands[-1] = 100
        self.assertEqual(self.rank(), [2, 1])
        self.dual[1] = 2
        self.assertEqual(self.rank(), [1, 2])

    def test_threshold_and_original_set(self):
        self.q[1, 1] = 1.5499
        self.q[2, 8] = 1.54
        self.assertEqual(self.rank(), [])
        self.q[2, 8] = 1.55
        self.assertEqual(self.rank(), [2])
        self.q[2, 3] = 0
        self.assertEqual(self.rank(), [])

    def test_risk_limits(self):
        self.risks[1] += [1000, -1000]
        self.risks[2] += [1001, -2000]
        self.assertEqual(self.rank(), [1])
        self.risks[1, 1] += 1
        self.assertEqual(self.rank(), [])

    def test_tenant_window(self):
        self.past[-3:, 1::2] = 80
        self.q[1, 2] = 1.55
        # B's previous three receipts plus original 960 Mbps exactly cover 1920.
        self.assertEqual(self.rank(), [2])

    def test_no_gain_or_lower_total(self):
        self.q[1, 7] = 0
        self.q[0, 1] = 4.
        self.assertEqual(self.rank(), [])

    def test_input_validation(self):
        for value in (np.nan, -1., np.inf):
            self.q[1, 7] = value
            with self.assertRaises(ValueError):
                self.rank()

    def test_causal_prefix(self):
        data = np.full((12,8), 300.)
        self.past = data[:4]
        before = self.rank()
        data[4:] = np.nan
        self.assertEqual(self.rank(), before)

    def test_deadline_and_baseline(self):
        # Inject only the two optional archive dependencies. No raw channels or IDs.
        codes = np.zeros((3, 1, 328))
        for i, num in enumerate(self.dual):
            x = codes[i, 0, 272:304].reshape(8, 4)
            x[:, 0] = self.q[i, 1:] > 0
            x[:num, 1] = 1
        def guarded(_):
            return SimpleNamespace(evaluator=lambda *_: np.zeros(7, dtype=int),
                                   previous=SimpleNamespace(data=None), bands=self.bands,
                                   candidates=codes, start_ns=1000)
        modules = {"admission.available": SimpleNamespace(safety=lambda *_: (None, None, self.risks)),
                   "shared_delivery.cost": SimpleNamespace(Worker=guarded, COPY_NS=3000000,
                                                           ALLOWANCE_NS=44000000)}
        with patch.dict(sys.modules, modules):
            for enabled, cell, spent, expected in [(False,2,0,0), (True,1,0,0),
                                                   (True,2,35000000,2), (True,2,35000001,0)]:
                worker = roster.Worker({"protect_roster":enabled})
                with patch.object(roster, "perf_counter_ns", return_value=spent+1000):
                    decision = worker.evaluator(self.q, self.past, cell, 4)
                self.assertEqual(decision[1], expected)


if __name__ == "__main__":
    unittest.main()
