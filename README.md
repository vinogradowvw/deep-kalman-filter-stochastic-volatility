# Stochastic Volatility as a Deep Kalman Filter

One-day-ahead forecasts of the daily volatility of SPY with stochastic volatility (SV) models of growing
flexibility. The classical model treats the log-variance $h_t$ as a hidden AR(1) state:

$$
h_t = \mu + \phi (h_{t-1} - \mu) + \sqrt{Q}\,\eta_t, \qquad r_t = e^{h_t/2} \varepsilon_t,
\qquad \eta_t, \varepsilon_t \sim N(0, 1).
$$

The deep Kalman filter replaces the AR(1) with a neural network that also sees yesterday's price data.
The full description and results are in [REPORT.pdf](REPORT.pdf).

## Models

| model | state equation | estimation | notebook |
|---|---|---|---|
| MCMC-SV | AR(1) | particle Gibbs | [mcmc-sv](experiments/mcmc-sv.ipynb) |
| IN-SV | AR(1) | variational, inference network | [in-sv](experiments/in-sv.ipynb) |
| DKF-SV | MLP | variational, inference network | [dkf-sv](experiments/dkf-sv.ipynb), [without inputs](experiments/dkf-sv-no-inputs.ipynb) |
| GRU-SV | MLP with a GRU memory | variational, inference network | [gru-sv](experiments/gru-sv.ipynb), [without inputs](experiments/gru-sv-no-inputs.ipynb) |

All models forecast with a particle filter. The benchmark is the RiskMetrics EWMA.

## Results

Test period 2020-01-02 to 2026-12-04 (1741 days). NLL and QLIKE: lower is better. Mean $z_t^2$, with
$z_t = r_t / \hat\sigma_t$, should be 1, and a value above 1 means that volatility is under-predicted.

| model | NLL | QLIKE | mean $z_t^2$ |
|---|---|---|---|
| MCMC-SV | −3.193 | −8.162 | 1.15 |
| IN-SV | −3.193 | −8.166 | 1.13 |
| DKF-SV, no inputs | −3.192 | −8.161 | 1.19 |
| GRU-SV, no inputs | −3.195 | −8.174 | 1.18 |
| DKF-SV | **−3.227** | **−8.233** | 1.32 |
| GRU-SV | −3.224 | −8.223 | 1.36 |
| EWMA | −3.146 | −8.130 | 1.14 |

The daily price inputs improve the forecasts. A neural state equation without them does no better than the AR(1).

## How to run

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.15 if it is missing.

```bash
uv sync
uv run scripts/fetch_data.py SPY --start 2000-01-01 --end 2026-12-05
```

The second command downloads the prices from Yahoo Finance to `data/raw/`. The data and the fitted models are
not in the repository.

Then run the notebooks in `experiments/`, either in an editor with the `.venv` kernel or from the command line:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 experiments/mcmc-sv.ipynb
```

1. `mcmc-sv` comes first, because `in-sv` compares itself with the saved MCMC model.
2. `in-sv`, `dkf-sv`, `dkf-sv-no-inputs`, `gru-sv` and `gru-sv-no-inputs` can run in any order.
3. `comparison` comes last. It loads all saved models and computes the numbers of the report.

Each model notebook saves its model and forecasts to `models/`. Fitting took between 4 and 33 minutes per model
on a 6-core CPU, and no GPU is needed. The notebooks are stored with their outputs, so the results can be read
without running anything.

## Structure

```
REPORT.pdf                 the report
experiments/               one notebook per model, and the comparison
scripts/fetch_data.py      downloads the prices
src/data/                  loading of prices, returns and model inputs
src/deep_kalman_filter/    the models: mcmc_sv.py, in_sv.py, dkf_sv.py (DKF-SV and GRU-SV)
src/evaluation/            forecast metrics, diagnostic plots, saving of models
```

MCMC-SV and IN-SV use the particle filter of [ProbabilisticNN](https://pypi.org/project/ProbabilisticNN/).
