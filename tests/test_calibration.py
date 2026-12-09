"""Calibration maths used by scripts/calibrate_and_probe.py; runs without the model."""
import importlib.util
import unittest
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('cal', Path(__file__).resolve().parents[1] / 'scripts/calibrate_and_probe.py')
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = rng.integers(0, 4, 4000)
        true_logits = rng.normal(0, 1.5, (4000, 4))
        true_logits[np.arange(4000), self.labels] += 1.5
        self.true_logits = true_logits
        # Re-sample labels from the true probabilities so true_logits are calibrated by construction.
        p = cal.softmax(true_logits)
        self.labels = np.array([rng.choice(4, p=row) for row in p])

    def test_softmax_rows_sum_to_one(self):
        self.assertTrue(np.allclose(cal.softmax(self.true_logits, 2.0).sum(1), 1))

    def test_recovers_temperature_of_overconfident_logits(self):
        t = cal.fit_temperature(self.true_logits * 3.0, self.labels)
        self.assertAlmostEqual(t, 3.0, delta=0.35)

    def test_calibrated_logits_have_low_ece_and_scaling_helps(self):
        good, _ = cal.ece(cal.softmax(self.true_logits), self.labels)
        bad, _ = cal.ece(cal.softmax(self.true_logits * 3.0), self.labels)
        fixed, table = cal.ece(cal.softmax(self.true_logits * 3.0, cal.fit_temperature(self.true_logits * 3.0, self.labels)), self.labels)
        self.assertLess(good, 0.03)
        self.assertGreater(bad, 0.1)
        self.assertLess(fixed, 0.04)
        self.assertEqual(sum(row['n'] for row in table), len(self.labels))

    def test_auroc(self):
        self.assertEqual(cal.auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(cal.auroc([0.1], [0.9]), 0.0)
        self.assertEqual(cal.auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(cal.auroc([], [0.5]))

if __name__ == '__main__':
    unittest.main()
