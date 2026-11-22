"""LSTM recipe training: network creation, purged epoch selection and refit.

Consumers: the LSTM recipe bindings (``model_lib.models.lstm``), the selection
driver (via recipe hooks) and the publishing/freeze path. TensorFlow is
imported inside the functions that need it so the module can be imported for
inspection without loading the backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from model_lib.models.config import ExperimentConfig
from model_lib.models.data import (
    build_cumulative_log_return_targets,
    calculate_target_scaling_statistics,
    fit_feature_preprocessor,
    prepare_masked_training_arrays,
    select_training_forecast_origins,
    transform_feature_rows,
)
from model_lib.models.lstm.inference import FittedSeedModel
from model_lib.randomness import seed_everything

Array = NDArray[Any]


def elementwise_squared_error(actual: Any, predicted: Any) -> Any:
    """Keep sample and lead dimensions so missing targets receive zero loss weight."""
    import tensorflow as tf

    return tf.square(actual - predicted)


def create_lstm_model(n_features: int, config: ExperimentConfig) -> Any:
    """Create the fixed 32-unit LSTM and 21-output standardized-return network."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((config.lookback, n_features)),
            tf.keras.layers.LSTM(32, dropout=0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(len(config.leads)),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss=elementwise_squared_error,
    )
    return model


def select_purged_epoch_origins(origins: Array) -> tuple[int, Array, Array]:
    """Reserve the last 15% of origins and purge training targets crossing its start."""
    if len(origins) < 100:
        raise ValueError("At least 100 eligible training origins are required.")
    split = int(origins[int(0.85 * len(origins))])
    # Purging removes any training label whose target lands inside the reserved
    # tail, so epoch selection cannot peek at the rows it is validated against.
    training = origins[origins + 21 < split]
    validation = origins[origins >= split]
    if len(training) < 80 or len(validation) < 15:
        raise ValueError("Insufficient origins after the epoch-validation purge.")
    return split, training, validation


def choose_training_epoch_count(
    features: pd.DataFrame,
    prices: Array,
    columns: tuple[str, ...],
    cutoff: int,
    seed: int,
    config: ExperimentConfig,
) -> int:
    """Choose duration using a purged chronological tail inside this fit's training block."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    seed_everything(seed)
    tf.keras.utils.set_random_seed(seed)
    origins = select_training_forecast_origins(prices, cutoff, config)
    split, training, validation = select_purged_epoch_origins(origins)
    preprocessor = fit_feature_preprocessor(features, columns, split - 1)
    transformed = transform_feature_rows(preprocessor, features, columns, cutoff)
    labels, _ = build_cumulative_log_return_targets(
        prices, training, split - 1, config.leads
    )
    mean, std = calculate_target_scaling_statistics(labels)
    train_x, train_y, train_mask = prepare_masked_training_arrays(
        transformed, prices, training, split - 1, mean, std, config
    )
    val_x, val_y, val_mask = prepare_masked_training_arrays(
        transformed, prices, validation, cutoff, mean, std, config
    )
    model = create_lstm_model(len(columns), config)
    history = model.fit(
        train_x,
        train_y,
        sample_weight=train_mask,
        validation_data=(val_x, val_y, val_mask),
        epochs=config.max_epochs,
        batch_size=32,
        shuffle=False,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=config.patience, restore_best_weights=True
            )
        ],
    )
    losses = np.asarray(history.history["val_loss"])
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite epoch-validation loss.")
    return int(np.argmin(losses)) + 1


def refit_lstm_on_available_training_data(
    features: pd.DataFrame,
    prices: Array,
    columns: tuple[str, ...],
    cutoff: int,
    seed: int,
    config: ExperimentConfig,
) -> FittedSeedModel:
    """Choose epochs, then fit fresh preprocessing/network using all allowed training rows."""
    import tensorflow as tf

    # First choose training duration on a purged tail; then start a fresh model.
    # The final refit deliberately re-initializes the network: reusing the
    # epoch-selection model would couple the chosen duration to its random path.
    epochs = choose_training_epoch_count(
        features, prices, columns, cutoff, seed, config
    )
    tf.keras.backend.clear_session()
    seed_everything(seed)
    tf.keras.utils.set_random_seed(seed)
    preprocessor = fit_feature_preprocessor(features, columns, cutoff)
    transformed = transform_feature_rows(preprocessor, features, columns, cutoff)
    origins = select_training_forecast_origins(prices, cutoff, config)
    labels, _ = build_cumulative_log_return_targets(
        prices, origins, cutoff, config.leads
    )
    mean, std = calculate_target_scaling_statistics(labels)
    inputs, response, weights = prepare_masked_training_arrays(
        transformed, prices, origins, cutoff, mean, std, config
    )
    model = create_lstm_model(len(columns), config)
    model.fit(
        inputs,
        response,
        sample_weight=weights,
        epochs=epochs,
        batch_size=32,
        shuffle=False,
        verbose=0,
    )
    return FittedSeedModel(
        model, preprocessor, columns, mean, std, epochs, seed, cutoff
    )
