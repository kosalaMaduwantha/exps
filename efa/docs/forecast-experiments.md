# Forecast experiments to try after the EDA

Each factor notebook documents what to train, why it is plausible, and what could go wrong. Use last-value persistence as the common benchmark. This is a shortlist, not a performance ranking.

| Factor | Candidates beyond last value |
| --- | --- |
| [LBFPR](../model-training/LBFPR/exploration.ipynb) | Damped Holt, simple exponential smoothing, seasonal naïve |
| [UnEmpRate](../model-training/UnEmpRate/exploration.ipynb) | Level AR(1), simple exponential smoothing, seasonal naïve |
| [GDP](../model-training/GDP/exploration.ipynb) | AR(1) on the reported growth rate, trailing four-quarter mean |
| [NCPI](../model-training/NCPI/exploration.ipynb) | Simple exponential smoothing on the log index; recent-window log drift as a secondary test, within the 2022 Q1 onward segment |
| [AWPLR](../model-training/AWPLR/exploration.ipynb) | Level AR(1), level AR(2), simple exponential smoothing |
| [ER](../model-training/ER/exploration.ipynb) | Log random walk with drift; log ARIMA(1,1,0) as a secondary test |

## Suggested evaluation

1. **Define the forecast origins and test period.** Start at an origin with enough observations for every candidate in that comparison. Reserve the latest comparable quarters for a final check. At each origin, estimate model parameters and any transformations only from observations available by then. If you obtain release dates, use those to establish availability.
2. **Compare like for like.** Evaluate one to four quarters ahead on the same observed targets for each candidate. Score any log models after transforming predictions back to the original scale. Do not score missing labour quarters or comparisons across the possible NCPI base break.
3. **Report MAE, RMSE, and the number of errors per horizon.** MAE measures typical absolute error and RMSE gives more weight to large misses. Use percentage points for differences between percentage rates, index points for NCPI, and LKR/USD for ER. Compare against persistence and check errors in quiet and volatile stretches separately. The short NCPI segment will yield especially few four-quarter comparisons, so avoid treating one ranking as decisive.
