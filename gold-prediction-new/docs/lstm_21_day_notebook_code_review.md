# Notebook 08: external-feature LSTM code review and refactoring guide

## What changed and why

The original notebook screened single columns with mutual information, correlation and VIF, tested groups separately, then voted across folds. The refactor instead compares five predefined feature sets using their actual sequence forecasts. This gives interactions and feature paths a chance to help the LSTM.

The forecasting policy explicitly requires external inputs. This is a constraint, not proof of higher accuracy. Gold-only and unchanged-price persistence remain references. Relative MAE at leads 1, 5, 10 and 21 decides selection. Directional accuracy is reported separately.

Reusable code is in `model_lib/experiments/lstm_21_day.py`; notebook 08 explains and runs the workflow. All functions take explicit data or settings rather than reading hidden notebook globals.

## Notebook stages

1. Locate the project and load notebook 01's prepared data and chronological folds.
2. Define settings, candidate groups, and audit feature availability.
3. Display an example split and the corresponding labels and masks.
4. Inspect the training functions.
5. Compare candidates on inner blocks, then report selected models on later outer blocks.
6. Refit the final external candidate and save its three-seed ensemble and forecast.
7. Draw development diagnostics and the future path from memory or saved CSVs.

Existing chart logic is retained. Stale notebook outputs were cleared because they belonged to the previous selection process. The original notebook, including local edits and outputs, is backed up under `artifacts/notebook_backups/`.

## Settings and data structures

`ExperimentConfig` holds the fixed 20-row context, leads 1..21, checkpoints, three seeds (42, 43, 44), three inner blocks, stride 5, up to 40 epochs, patience, screening thresholds, and tie tolerance. Smoke mode uses one seed, one outer fold, two epochs and stride 10. It still compares all five candidates and all three inner blocks.

`FeatureCandidate` declares an identifier, external groups and ordered columns. `uses_external_features` distinguishes external candidates from the gold reference.

`ChronologicalSplit` records an inclusive training cutoff and inclusive evaluation stop. `FittedSeedModel` owns the network, ordered columns, fitted preprocessor, target scaling, epoch count, seed and cutoff. `EvaluationResult` collects tables and the final candidate identifier.

The five sets are gold-only, gold + rates/dollar, gold + rates/dollar/risk, gold + rates/dollar/inflation, and gold + all five external groups including oil. Calendar and alternative gold features are outside this comparison. No final 15-column cap silently removes predefined inputs.

## Data and screening functions

### prepare_experiment_features

Checks equal ordered price/feature indices and positive finite observed prices, copies prepared features and adds `log(price).diff()`. A missing quote causes returns touching that quote to stay missing. It checks that all predefined feature columns exist.

### audit_external_feature_availability

Copies the availability inventory, flags monthly inputs and records that historical vintages are unverified. Full-history missingness is diagnostic only; it does not decide feature inclusion. The source data has monthly dollar observations and assumed publication dates.

### screen_candidate_training_columns

For each candidate column, takes feature rows through the inclusive training cutoff and treats infinities as missing. It measures observed coverage and number of distinct values. The five gold baseline columns are always retained; external columns require at least 60% coverage and three distinct values. Returns ordered kept columns and a table of reasons.

It does not use mutual information, VIF, correlation or importance as exclusion rules. Screening is repeated inside each fit boundary, so no validation or outer-period data determines the screen.

## Origin, sequence and target construction

### select_training_forecast_origins

Starts after sufficient history, keeps only origins whose final target fits within the training cutoff, requires an observed positive anchor and at least one observed future quote, and excludes unreliable context associated with long quote gaps.

The upper origin bound is `cutoff - 21`, inclusive. This ensures every possible target index is in bounds; individual missing target values are handled by masks.

### select_evaluation_forecast_origins

Begins strictly after the training cutoff, spaces origins by stride, and stops early enough that origin + 21 is at or before the evaluation stop. Missing anchor quotes are removed. A stride of 5 reduces computation but does not make 21-row forecasts independent.

### build_cumulative_log_return_targets

1. Validates a one-dimensional integer origin array and target index bounds.
2. Computes `targets = origins[:, None] + leads[None, :]`. New axes allow broadcasting to a matrix of shape (number of origins, 21).
3. Validates finite positive origin prices.
4. Creates a NaN target-price matrix, and reads prices only for targets inside the cutoff.
5. Rejects malformed observed target prices. Missing quotes remain allowed.
6. Builds the Boolean mask and calculates log(target / anchor) only at valid positions.
7. Returns aligned label and mask arrays.

Example: anchor 100 and future prices 110 and 105 give log returns about 0.0953 and 0.0488. These are cumulative from 100, not consecutive returns. Missing targets and post-cutoff targets are NaN/False. Unlike the old function, post-cutoff target values are not read to calculate labels.

### build_feature_sequence_windows

Slices rows `origin - lookback + 1 : origin + 1` for each origin, stacks them, and converts to float32. The slice includes the origin and has exactly 20 rows. Output shape is (samples, 20, features).

### calculate_target_scaling_statistics

Uses nanmean and nanstd on training labels independently for each lead. Every lead needs observed labels. A near-zero standard deviation is replaced by 1 to prevent division by zero.

### prepare_masked_training_arrays

Builds targets and masks, standardizes observed targets and replaces missing targets with zero placeholders. Returns feature windows, float32 responses and float32 mask weights. The weights make missing labels contribute zero loss; the zero placeholder is not an invented observed return.

## Training functions

### fit_feature_preprocessor / transform_feature_rows

Fit a median imputer then StandardScaler on rows through the training boundary. Transform later rows without updating fitted statistics. Columns are always selected in the saved order; infinity is consistently treated as missing.

### create_lstm_model / elementwise_squared_error

The network contains:
- Input: (20, number of features).
- LSTM: 32 units, dropout 0.2.
- Dense: 16 units with ReLU.
- Dense: 21 linear outputs.

Adam uses learning rate 0.001 and gradient clipping norm 1. The squared-error loss retains the sample and lead dimensions so per-lead sample weights can mask missing targets. Masked loss is not explicitly normalized by each lead's observed count; changing that would be a separate modeling decision.

### select_purged_epoch_origins

Reserves the final 15% of eligible training origins for epoch validation. Earlier origins are retained only when their lead-21 target is strictly before the validation start. Checks minimum sample counts instead of quietly falling back to random validation.

### choose_training_epoch_count

Clears the Keras session, sets Python/NumPy/TensorFlow seeds and constructs the purged epoch split. Fits preprocessing and target scaling on its training portion, then builds training and validation arrays with the same fitted statistics. Fits chronologically, monitoring masked validation loss with early stopping. Returns the epoch of minimum finite validation loss.

### refit_lstm_on_available_training_data

Calls epoch selection, clears the old network, resets seeds and fits fresh preprocessing and target scaling on all allowed training history. Creates a fresh network and trains it for the selected epoch count. Returns everything required for reproducible inference.

There are three validation roles: the internal tail chooses epoch count, inner blocks compare candidates, and outer blocks report the feature-selection procedure. They must not be conflated.

## Prediction and scoring functions

### predict_seed_log_returns

Transforms rows only through the latest requested origin, constructs windows and calls the network in inference mode. Reverses target scaling using predicted_standardized_return * training_std + training_mean.

### calculate_forecast_metrics

For each lead, uses the same observed-target mask to calculate:
- Return MAE and RMSE.
- Persistence return MAE = mean absolute actual log return.
- Relative MAE = model return MAE / persistence return MAE.
- Price MAE after anchor * exp(return) conversion.
- Directional accuracy on non-flat actual returns.

A relative MAE below 1 beats the unchanged-price benchmark. Nonfinite predictions fail immediately. A zero persistence denominator yields NaN, so required checkpoint scoring rejects that comparison.

### calculate_checkpoint_selection_score

Selects leads 1, 5, 10 and 21 and averages their relative MAEs equally. Rejects missing or nonfinite required scores.

Example: checkpoint ratios 0.90, 1.00, 1.10 and 0.80 give 0.95. This is an average of ratios, not a dollar-error percentage. Training uses squared error, while candidate selection uses relative MAE.

### build_prediction_rows

Produces one record per observed origin/lead with dates, actual price, predicted price and unchanged-price baseline. Missing target quotes are omitted. Prices are reconstructed from cumulative returns with anchor * exp(return).

## Candidate comparison and selection

### build_inner_validation_splits

For outer cutoff 1473 and validation_steps 360, boundaries are:
- Train through 1113; validate origins after 1113 with targets through 1233.
- Train through 1233; validate through 1353.
- Train through 1353; validate through 1473.

All inner validation lies inside the outer training block. Models use expanding training histories.

### evaluate_candidate_across_validation_splits

For each non-holdout outer fold and each inner block:
1. Construct origins, labels and masks once for all candidates.
2. Screen each candidate using its training cutoff.
3. Train each of the three seeds and save per-seed scores.
4. Average predicted log returns across seeds before scoring the ensemble.
5. Save grouped importance as a diagnostic.

A candidate with no remaining external column is ineligible. Training failures stop the comparison rather than silently changing its sample. After the inner comparisons, select a candidate, refit it and gold-only on the outer training block, and evaluate both plus persistence on identical later origins.

### select_best_external_feature_candidate

Reads ensemble inner scores only. Requires every compared inner block to be present, eligible and finite. Gold-only cannot win because external inputs are a declared requirement.

Ranks candidates by equally weighted mean inner relative MAE. Candidates within 0.001 of the minimum are tied; fewer declared columns wins, then identifier. Final ranking averages the inner blocks across development folds. Outer scores never influence this ranking.

External eligibility is not a guarantee of beating references. The report explicitly answers both questions.

### measure_feature_group_importance

Circularly shifts all retained channels of a group together over the inner context/evaluation region, predicts without retraining and records the increase in checkpoint relative MAE. Repeats summarize sensitivity. Positive importance means worse predictions after shifting. It is neither causal evidence nor a feature-selection gate. Correlated groups and the artificial shift intervention limit interpretation.

## Final forecast and saved artifacts

### save_final_forecast_and_report

Screens the winning candidate on available history, refits its three seed networks, predicts from the latest observed origin and averages their log returns. Converts the result to prices and assigns Monday-Friday future dates. Dates are not exchange-holiday aware.

Saves diagnostic tables, configuration, selection report, model states and forecast to `artifacts/lstm_21_day_external/`. Reloads the ensemble and asserts prediction parity. Smoke mode raises before final publication. A final all-history refit does not have a fresh untouched-test accuracy estimate.

### save_ensemble / load_ensemble / forecast_from_saved_ensemble

The manifest records the schema, aggregation rule, settings and member filenames. Each seed has its own network and preprocessing state. Loading uses compile=False for inference. Forecasting restores each member and averages log-return predictions, preserving its saved feature order.

Only load trusted local model/joblib files. The ensemble is isolated from the API/dashboard's served model.

## How to run and interpret

Run notebook 08 top to bottom, or use:

~~~text
./env/Scripts/python.exe scripts/run_lstm_21_day_external.py --smoke
./env/Scripts/python.exe scripts/run_lstm_21_day_external.py
~~~

Smoke uses a separate diagnostics directory and cannot save a final forecast. Full mode can take substantially longer because it trains each candidate at multiple boundaries and seeds.

Inspect candidate_ranking.csv, inner_candidate_scores.csv, development_metrics_by_lead.csv and selection_report.md. Per-seed and per-block variation is descriptive; overlapping horizons and repeated selection preclude treating observations as independent. Historical revisions and assumed release dates remain data limitations.

The final candidate is chosen from inner evidence; outer results describe fold-specific selection. No result establishes that the latest refitted model will outperform persistence on new data.

## Safe refactoring boundaries

Preserve feature ordering, positional indexing, inclusive cutoffs, 20-row windows, 21 cumulative outputs, missing-label masks, training-only statistics and mean-log-return aggregation. Preserve independent seeds and identical evaluation samples. Do not let outer scores enter ranking or let smoke publish final models.

Tests cover boundary alignment, missing labels, purged epoch training, training-only screening/preprocessing, selection and ties, external eligibility, persistence scores, Keras weighting and ensemble save/reload parity.

### summarize_candidate_comparisons

Summarizes within-block seed variation and pairs each selected outer forecast with gold-only and persistence on the same fold and lead. Positive error improvement means the selected model has lower error. These are descriptive comparisons and never enter ranking. Saved outputs are inner_seed_variability.csv and outer_paired_comparisons.csv.

## Background references

- [Forecasting evaluation and chronological cross-validation](https://otexts.com/fpp3/toolbox.html).
- [Permutation importance and correlated features](https://scikit-learn.org/stable/modules/permutation_importance).
- [Historical macroeconomic releases and revisions](https://fred.stlouisfed.org/docs/api/fred/alfred.html).
- [Gold return attribution and changing economic drivers](https://www.gold.org/goldhub/tools/gold-return-attribution-model). Attribution is distinct from predicting unknown future returns.

## Verified full comparison

The full three-fold, three-seed run completed successfully. The final external candidate was macro_drivers, with 13 inputs: five gold baseline columns plus rates, monthly dollar and inflation/policy features. Its mean inner checkpoint relative MAE was 1.017036, compared with 1.014744 for gold-only and 1.000000 for persistence. External inclusion was a constraint; an aggregate accuracy gain was not demonstrated.

Outer selected-model checkpoint scores were 1.091895 for market_risk in cv_1, 1.012365 for broad_external in cv_2, and 0.987789 for macro_drivers in cv_3. These evaluate fold-specific choices, not the final all-history model.

Verification passed: 10 focused tests, three existing recipe tests, scoped type checks, every notebook cell in smoke mode, the complete balanced comparison, three-seed save/reload forecast parity, positive finite forecast prices, all five final charts, and git diff whitespace checks. The repository-wide type checker requires application dependencies absent from the training environment; the experiment and runner were checked independently with the equivalent strict function-annotation settings.

The saved forecast originates at the latest available quote, 2026-10-26. It is not a forecast rebased to the current calendar date. Outputs and the complete selection explanation are in artifacts/lstm_21_day_external/.
