# DRQ · Discrepancy-Guided Residual Quantiles

Reference implementation for **Discrepancy-Guided Conditional Residual Distributions for Conformal Time-Series Forecasting**.

A point forecast can be unusually high or low relative to recent observations even when past errors look ordinary. How should that disagreement move the two ends of a prediction interval?

DRQ (DRQ-Forest in the manuscript) compares the issued forecast with six causal references. An ensemble of randomized trees partitions the resulting discrepancies and historical features using both signed and absolute residuals. Each tree distributes equal mass across the training observations in the query leaf. Averaging these distributions gives a **single conditional residual distribution** for all quantile levels.

The forest stays fixed during evaluation. As outcomes arrive, a rolling conformal correction updates each interval using the latest 400 available scores.

## Main results

The manuscript compares ten methods on 16 forecasting tasks across six datasets, with 800 test origins per task.

| Nominal coverage | Mean empirical coverage | Lowest Winkler score | Mean Winkler reduction vs. ResCP |
| ---: | ---: | ---: | ---: |
| 90% | 90.34% | 13 / 16 tasks | 27.14% |

The reduction averages the percentage improvement within each task, giving each task equal weight. DRQ also ranked first on the same 13 tasks at 80% and 95%. The three Exchange tasks were the exceptions. These are empirical results, with no guarantee of conditional coverage under arbitrary time dependence.

## Quick start

Use Python 3.11 in a fresh virtual environment. Run from the repository root.

~~~bash
python -m pip install -r requirements.txt
python run.py
~~~

The default example generates a synthetic seasonal series locally. It exercises fitting, delayed score updates and evaluation without downloading data. Its metrics are independent of the manuscript results.

## Evaluate a forecast series

Prepare one CSV per task with three numeric columns. Each row represents a **target time**.

| Column | Meaning |
| --- | --- |
| time | Consecutive integer time index. Preserve the original offset for seasonal phase. |
| y | Observed target value in the evaluation units. |
| forecast | Point forecast for this row, issued exactly h steps earlier. |

Keep gaps on the time grid. Leave unavailable forecasts blank and preserve observed values where available. Use the same units for both series. Avoid shifting an already target-aligned forecast a second time.

~~~bash
python run.py series.csv --lead 7 --period 144 --output intervals.csv
~~~

The console reports empirical coverage, mean width and Winkler score. The optional CSV contains origin and target times, observations, forecasts and both endpoints at each level.

## Manuscript protocol

| Dataset | Point forecasters | Lead | Period |
| --- | --- | ---: | ---: |
| Solar | GRU, ARIMA, Transformer | 1 | 24 |
| Beijing | GRU, ARIMA, Transformer | 1 | 24 |
| Exchange | GRU, ARIMA, Transformer | 8 | 5 |
| Electricity | GRU, ARIMA, Transformer | 7 | 144 |
| Traffic | GRU, Ridge | 1 | 24 |
| Weather | GRU, Ridge | 1 | 144 |

1. Keep origins with finite residuals at both origin and target. Reserve the final 800 eligible origins for testing. Of the preceding N origins, use the last floor(N/6) for calibration, clipped to 200–600. Training targets must be observed by the first calibration origin.
2. Fit 48 extremely randomized trees with minimum leaf size 36, feature fraction 0.72 and seed 811. Query equal-tailed residual quantiles at 90%, 80% and 95% coverage.
3. At origin s, include scores only from origins i satisfying i + h ≤ s. Apply the linearly interpolated empirical quantile of the latest scores to the raw bounds. Add the issued point forecast to obtain the target interval.

For explicit splits, call [predict](drq.py) with zero-based origin positions. It returns raw residual bounds for calibration and test rows, then calibrated residual bounds for test rows. [run.py](run.py) implements the chronological split and evaluation.

Exact agreement requires the same frozen point forecasts, target grid, masks and evaluation units. This repository covers the interval estimator and evaluation stage. It excludes datasets, forecast training pipelines, checkpoints and competing implementations. The first four datasets follow the [ResCP benchmark](https://github.com/RobertoNeglia/reservoir-conformal-prediction). Consult the respective sources for data and software terms.
