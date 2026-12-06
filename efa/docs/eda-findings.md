# Dataset and exploratory findings

**Source:** `data/Dataset.xlsx`, `Sheet2`. The [preprocessing notebook](../data-preprocess/preprocess.ipynb) validates the calendar and exports `data/preprocessed_dataset.csv`. The analysis covers 42 consecutive calendar quarters, 2016 Q1–2026 Q2. `date` is the first day of the labelled quarter, e.g. `2026 Q2` → `2026-04-01`; actual release dates and revision histories are not provided.

| Factor | Usable observations | Pattern that matters for forecasting |
| --- | ---: | --- |
| [Labour force participation](../model-training/LBFPR/exploration.ipynb) | 41 | Multi-year decline followed by a rebound. A weak quarter pattern is not stable across halves of the sample. |
| [Unemployment](../model-training/UnEmpRate/exploration.ipynb) | 41 | Persistent but lower recently than during the pandemic. Q3 tends to be higher and Q4 lower after detrending, though the differences are modest. |
| [GDP growth](../model-training/GDP/exploration.ipynb) | 42 | Persistent at short lags, with large shocks and a steadier recent period. The workbook does not specify whether the reported growth rate is YoY or QoQ. |
| [Headline NCPI](../model-training/NCPI/exploration.ipynb) | 18 on working segment | The sheet contains both `base 2013=100` and `base 2021=100` notes without a dated mapping. The level drops across 2021 Q4–2022 Q1. Compare changes only within the provisional 2022 Q1 onward segment until the source confirms the base or supplies a linked history. |
| [Prime lending rate](../model-training/AWPLR/exploration.ipynb) | 42 | Persistent rates reversed after the 2022 spike. The second lag is worth testing, but the spike and reversal could drive that signal. |
| [Exchange rate](../model-training/ER/exploration.ipynb) | 42 | Strong level persistence; a large 2022 depreciation dominates the change distribution and influences estimated drift. |

The labour blanks at 2026 Q2 remain blank. Each factor notebook shows the actual observations and sensitivity checks used to reach its conclusions. See the [candidate list and evaluation plan](forecast-experiments.md) for the next step.
