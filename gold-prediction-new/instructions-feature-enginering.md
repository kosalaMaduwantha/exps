# Agent Instructions: Feature Selection for LSTM Gold Price Forecasting

## 1. Objective

Brainstorm, implement, and validate a **feature selection process** for an LSTM that forecasts gold. The inputs are daily gold prices plus external indicators (interest rate, CPI, fuel/oil price, and similar). The goal is a small, stable, economically sensible feature set that improves out-of-sample performance, not the best-looking backtest.

**Primary target:** next-day (or next-week) gold **log return**, not raw price.

## 2. Context Summary (decisions already made)

| Topic | Decision | Reason |
|---|---|---|
| Target | `log(P_t / P_{t-1})`, shifted by -1 | Raw price is non-stationary; an LSTM on raw price just copies yesterday's value and looks good on plots |
| Features | Stationary transforms (returns, differences, YoY) | Correlating trending levels gives spurious results |
| Scaling | `StandardScaler`, fit on train only | Sigmoid/tanh gates saturate on large inputs; scale differences let big features dominate; fitting on all data leaks the future |
| Splitting | Chronological, walk-forward (`TimeSeriesSplit`) | Shuffled K-fold leaks future data; multiple folds expose regime instability |
| Selection scope | Run **inside each training fold only** | Selecting on the full dataset leaks information |
| Feature count | About 8-15 final features | Small datasets (a few thousand daily rows) overfit easily |
| Macro data | Shift by publication lag, forward-fill | Prevents using data that was not yet public |

## 3. Feature Selection Philosophy

1. **Start from economics, not correlation.** Candidates: real yields, USD index, VIX, equity returns, oil, silver/gold ratio, ETF flows. Fuel price is weak or indirect, so test it rather than assume it helps.
2. **Combine overlapping variables.** Prefer real yield over separate interest rate and CPI.
3. **Transform before judging.** Use changes and returns, not levels.
4. **Fewer is better.** Most indicators add noise.
5. **Demand stability.** A feature must help consistently across folds and regimes (e.g. 2020 vs. 2023).
6. **Mind frequency mismatch.** Monthly variables (CPI) are constant across ~21 daily rows and add little to daily forecasts. They matter more for weekly or monthly horizons.

## 4. Pipeline (execute in order, per walk-forward fold)

### Step 0: Data prep (once, before folds)
- Align all series to daily frequency; forward-fill (never back-fill or interpolate across the future).
- Shift slow macro series by their publication lag.
- Build stationary features:
  - Price-like series (USD, oil, S&P, silver): log returns
  - Rate-like series (yields, VIX, interest rate): first differences
  - CPI: YoY % change or surprise vs. expectations
  - Gold-derived: lagged returns, 5/20-day mean return, 20-day rolling volatility, RSI/MACD (keep one or two)
- Target: `gold_ret.shift(-1)`. Drop NaNs.

### Step 1: Split
- `TimeSeriesSplit(n_splits=4)` (expanding window). Consider `gap=WINDOW` to avoid overlap at the train/validation boundary.
- Never shuffle.

### Step 2: Correlation filter (train fold only)
- For each pair with |corr| > **0.85**, drop the one with the weaker absolute correlation to the target.

### Step 3: VIF filter (train fold only)
- VIF = 1 / (1 - R²) of each feature regressed on all others.
- Iteratively drop the highest-VIF feature while max VIF > **10**; recompute after each drop.
- Allow a "protected features" list (e.g. real yield) that is never dropped.
- Caveat: only detects linear redundancy.

### Step 4: Mutual information filter (train fold only)
- `mutual_info_regression(X, y)`; keep the top **N** (default 15; try 8-10 on small data).
- Captures nonlinear relevance (e.g. VIF spikes, thresholds). Scores will be small and noisy for daily returns, so treat rankings as rough.
- Optionally test lagged versions of features, since MI ignores in-window lag structure.

### Step 5: Scale and window
- Fit `StandardScaler` on train fold (features and target); transform validation.
- Sliding windows of 30-60 days, shape `(samples, timesteps, features)`; target aligned to the window's last step.

### Step 6: Train a modest LSTM
- 1-2 LSTM layers (32-128 units), dropout 0.2-0.3, Dense(1).
- Adam (lr 1e-3), Huber or MSE loss, batch 32-64.
- `EarlyStopping(restore_best_weights=True)` and `ReduceLROnPlateau` on validation loss.
- Fix random seeds.

### Step 7: Permutation importance (validation fold)
- For each feature, shuffle it across samples (preserving its internal time structure), repeat 5+ times, and record the increase in validation MSE vs. baseline.
- Positive = feature helps. Near zero or negative = noise.

### Step 8: Aggregate across folds
Build a summary table: `mean_importance`, `std`, `folds_selected`, `folds_positive`.
**Keep a feature only if** mean importance > 0 **and** it is positive in at least a majority of folds (e.g. 3 of 4).

### Step 9: Ablation testing
- Baseline: price-derived features only.
- Add one group at a time: rates, USD, risk (VIX), commodities, macro.
- Keep a group only if validation RMSE/MAE or directional accuracy improves consistently across folds.

### Step 10: Final validation
- Retrain on the stable feature set; evaluate on a **held-out final test period** never used in selection.
- Compare against baselines: zero-return/naive, ARIMA, linear regression, XGBoost.
- Report RMSE/MAE on returns **and** directional accuracy. If the LSTM cannot beat the baselines, say so.

## 5. Acceptance Criteria

- No data leakage: all selection, scaling, and tuning happen within training folds.
- Final feature count of roughly 8-15 (fewer for small datasets).
- Selected features are stable across folds and economically explainable.
- Selected-feature model beats (or honestly fails to beat) the baselines on a held-out test.
- Results are reproducible (seeds, versions, config logged).

## 6. Common Pitfalls (flag these if seen)

- Scaling or selecting features before splitting
- Using unlagged macro data (look-ahead bias)
- Predicting raw price and being fooled by a good-looking plot
- Judging performance on a single split or test period
- Treating a high importance score from one fold as meaningful
- Keeping redundant features, which makes permutation importance split credit and understate useful ones
- Over-trusting MI/VIF (linear or univariate screens), which is why the LSTM-based permutation check follows
- Reporting only RMSE; always include directional accuracy and naive baselines

## 7. Suggested Agent Roles (for multi-agent workflows)

| Agent | Responsibility |
|---|---|
| **Data Engineer** | Alignment, publication lags, forward-fill, stationary transforms, leakage audit |
| **Feature Researcher** | Economic rationale for candidates, proposes combinations (e.g. real yield), lag tests |
| **Selection Engineer** | Implements corr, VIF, MI filters inside walk-forward folds |
| **Modeler** | LSTM build, training, permutation importance, seeds and logging |
| **Validator / Skeptic** | Leakage checks, baseline comparisons, stability review, ablations; challenges any claim of improvement |

## 8. Kickoff Prompts

**Brainstorming:**
> Given daily gold prices and these indicators: [list your columns], propose a candidate feature set with economic justification for each. Specify the stationary transform, publication lag, and frequency for every variable. Flag overlapping variables and suggest combined alternatives (e.g. real yield). Do not select using correlation on raw levels.

**Implementation:**
> Implement a walk-forward feature selection pipeline in Python (pandas, scikit-learn, statsmodels, TensorFlow/Keras) following the steps in these instructions. All filtering and scaling must be fit on each training fold only. Output a per-feature stability table (mean importance, std, folds selected, folds positive) and a final recommended feature list.

**Review:**
> Audit this pipeline for data leakage, look-ahead bias in macro data, and unstable conclusions. Check the target alignment, the windowing, and scaler fit scope. Compare the selected-feature LSTM against naive, ARIMA, linear, and XGBoost baselines on a held-out test period.

## 9. Reference Implementation Outline

```python
X, y = load_data(path)                      # stationary features + next-day return
for train_idx, val_idx in TimeSeriesSplit(n_splits=4).split(X):
    cols = corr_filter(X_tr, y_tr)          # drop pairs with |corr| > 0.85
    cols = vif_filter(X_tr[cols])           # drop while max VIF > 10
    cols = mi_filter(X_tr[cols], y_tr)      # keep top-N by mutual information
    # scale on train only -> window -> train LSTM (early stopping)
    imp = permutation_importance(model, X_val_seq, y_val_seq, cols)
# aggregate across folds -> keep stable, positive-importance features
```

## 10. Hyperparameter Defaults

| Parameter | Default |
|---|---|
| Window | 30 (try 60) |
| Corr threshold | 0.85 |
| VIF threshold | 10 |
| MI top-N | 15 (8-10 for small data) |
| Folds | 4 |
| Permutation repeats | 5 |
| LSTM units / layers | 64 -> 32 / 2 |
| Dropout | 0.3 |
| Optimizer / LR | Adam / 1e-3 |
| Batch size | 32 |
| Early stopping patience | 10 |

## 11. Deliverables

1. Cleaned, documented dataset with transform and lag table
2. Feature selection code (reproducible, seeded)
3. Per-fold selected features and a stability summary table
4. Ablation results by feature group
5. Final model metrics vs. baselines on a held-out test
6. Short written conclusion: which features survived, why, and what did not help