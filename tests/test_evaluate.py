import tempfile
import unittest
from pathlib import Path

import numpy as np

from database import EMBEDDING_SIZE
from evaluate import (
    ProbeSample,
    build_synthetic_benchmark,
    evaluate_threshold,
    evaluate_thresholds,
    format_markdown_report,
    leave_one_out_authorized_metrics,
)


class EvaluateTests(unittest.TestCase):
    def test_perfect_separation_yields_zero_far_and_frr(self):
        vec_a = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        vec_a[0] = 1.0
        vec_b = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        vec_b[1] = 1.0

        database = {"ana": vec_a.reshape(1, -1)}
        probes = [
            ProbeSample(true_name="ana", embedding=vec_a),
            ProbeSample(true_name=None, embedding=vec_b),
        ]

        result = evaluate_threshold(database, probes, threshold=0.75)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.tn, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.fn, 0)
        self.assertAlmostEqual(result.accuracy, 1.0)
        self.assertAlmostEqual(result.f1, 1.0)
        self.assertAlmostEqual(result.far, 0.0)
        self.assertAlmostEqual(result.frr, 0.0)

    def test_synthetic_benchmark_and_markdown_report(self):
        database, probes = build_synthetic_benchmark(seed=7)
        metrics = evaluate_thresholds(database, probes, thresholds=(0.55, 0.75, 0.95))
        self.assertEqual(len(metrics), 3)
        report = format_markdown_report(metrics, latencies_ms=[12.0, 14.0, 13.0])
        self.assertIn("| Umbral L2 |", report)
        self.assertIn("PROCESS_EVERY_N_FRAMES", report)

    def test_leave_one_out_authorized_metrics(self):
        vec = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        vec[0] = 1.0
        database = {"eddy": np.vstack([vec, vec])}
        frr_by_threshold = leave_one_out_authorized_metrics(database, thresholds=(0.75,))
        self.assertAlmostEqual(frr_by_threshold[0.75], 0.0)


if __name__ == "__main__":
    unittest.main()
