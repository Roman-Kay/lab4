"""Проверки контракта, воспроизводимости и независимости от test_target."""
import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ensemble_models import run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput


class EnsembleContractTest(unittest.TestCase):
    def test_metrics_and_no_test_target_leakage(self):
        x, y = make_classification(n_samples=120, n_features=6, random_state=17)
        train_x, test_x, train_y, test_y = train_test_split(
            x, y, test_size=0.25, stratify=y, random_state=42)
        result = run_ensemble_experiment(EnsembleInput(train_x, train_y, test_x, test_y))
        changed = run_ensemble_experiment(EnsembleInput(train_x, train_y, test_x, 1 - test_y))
        self.assertEqual(result.model_name, changed.model_name)
        np.testing.assert_array_equal(result.probabilities, changed.probabilities)
        np.testing.assert_array_equal(result.predictions, changed.predictions)
        self.assertEqual(result.probabilities.shape, (len(test_y),))
        self.assertTrue(np.isfinite(result.probabilities).all())
        self.assertTrue(((result.probabilities >= 0) & (result.probabilities <= 1)).all())
        np.testing.assert_array_equal(result.predictions, result.probabilities >= 0.5)
        self.assertAlmostEqual(result.roc_auc, roc_auc_score(test_y, result.probabilities))
        for metric in (accuracy_score, precision_score, recall_score, f1_score):
            field = metric.__name__.removesuffix("_score")
            self.assertAlmostEqual(getattr(result, field), metric(test_y, result.predictions))


if __name__ == "__main__":
    unittest.main()
