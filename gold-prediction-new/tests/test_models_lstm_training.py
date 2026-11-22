"""TF-free checks for the LSTM recipe training helpers (no backend import needed)."""

import unittest

import numpy as np

from model_lib.models.config import ExperimentConfig
from model_lib.models.data import select_training_forecast_origins
from model_lib.models.lstm.training import select_purged_epoch_origins


class EpochPurgeTests(unittest.TestCase):
    """Verify the purged chronological tail used for epoch selection."""

    def setUp(self) -> None:
        self.config = ExperimentConfig()
        self.prices = np.linspace(100, 200, 500)

    def test_purge_keeps_training_targets_before_the_reserved_tail(self) -> None:
        origins = select_training_forecast_origins(self.prices, 450, self.config)
        start, training, validation = select_purged_epoch_origins(origins)
        self.assertLess(training.max() + 21, start)
        self.assertGreaterEqual(validation.min(), start)


if __name__ == "__main__":
    unittest.main()
