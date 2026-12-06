# Economic Factor Adjustment (EFA)

Notebook-based exploratory analysis for six quarterly Sri Lankan economic factors. Each notebook shows the evidence behind a shortlist of forecasting models to train and compare.

## Run the notebooks

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Open [the preprocessing notebook](data-preprocess/preprocess.ipynb) and run all cells. It reads `data/Dataset.xlsx` (`Sheet2`) and writes `data/preprocessed_dataset.csv` with a calendar-quarter start date. If you already have a fresh export, start at step 3.
3. Run any factor notebook from a fresh Python kernel. Each reads the CSV independently and includes its own code, charts, interpretations, and proposed model experiments.

| Factor | Notebook |
| --- | --- |
| Labour force participation | [LBFPR](model-training/LBFPR/exploration.ipynb) |
| Unemployment | [UnEmpRate](model-training/UnEmpRate/exploration.ipynb) |
| GDP growth as reported | [GDP](model-training/GDP/exploration.ipynb) |
| Headline National Consumer Price Index | [NCPI](model-training/NCPI/exploration.ipynb) |
| Average Weighted Prime Lending Rate | [AWPLR](model-training/AWPLR/exploration.ipynb) |
| Exchange rate | [ER](model-training/ER/exploration.ipynb) |

See [dataset notes](docs/eda-findings.md) for the calendar and source caveats, and [forecast experiment guidance](docs/forecast-experiments.md) for an evaluation plan and the candidate list. Written findings are specific to the supplied 2016 Q1–2026 Q2 snapshot; review them after updating the data.
