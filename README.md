# Forecasting SPY's next 15-minute return

Does knowing how volatile SPY has been help predict its next move? We compared an LSTM using price, volume and session features with variants that also see GARCH volatility estimates. We then tested a pretrained TimesFM model with longer histories and calibrated its output. On **10,889 held-out forecasts**, increasing G-TimesFM's history reduced its error, but the final calibration produced a constant forecast. We found little evidence that either model could consistently anticipate the sign or size of the next return.

## Read the project

| Stage | What to look for |
| --- | --- |
| [Check-in 1 · Problem and data](check-in-1.md) | Source, session calendar, missing bars and training-period return distributions |
| [Check-in 2 · LSTM baseline](check-in-2.md) | Four feature sets under the same architecture, three training seeds, illustrative successes and failures |
| [Check-in 3 · TimesFM extension](check-in-3.md) | Frozen backbone, two input configurations and a trained one-step output head |
| [Context experiment](check-in-3-long-context.md) · [Output adaptation](check-in-3-head-improvements.md) | Validation selection of the history length, calibration and residual Ridge, and paired uncertainty intervals |

**Final report:** [Data and evaluation](#data-and-evaluation) · [Held-out results](#held-out-results) · [Failure analysis and next experiment](#failure-analysis-and-next-experiment). [Reproduce the experiments](REPRODUCE.md).

## Two-minute demo

Open the [executed TimesFM notebook](scripts/03_timesfm_comparison.ipynb) on GitHub to view the model checks, test results and figures. The [executed LSTM notebook](scripts/02_lstm_garch_baseline.ipynb) shows the full progression from raw bars to predictions.

To reproduce the final calibration comparison on any computer with Python 3.8 or newer, run the following from a clone. It needs only the Python standard library.

```bash
python3 scripts/demo_calibration.py --forecast 10
```

The demo reconstructs test RMSE from aggregate statistics of the 10,889 observed returns and original forecasts. It then applies the two fitted calibrations to a hypothetical **+10 bp** forecast. Change the argument to `-10` and compare the outputs. TimesFM responds to the change. G-TimesFM stays at **+0.211215 bp**, the mean return in its calibration year. [Demo source](scripts/demo_calibration.py)

## Data and evaluation

The Alpaca SPY snapshot covers **January 4, 2016 through September 30, 2026**. Of 169,241 fifteen-minute OHLCV bars, 69,973 fell within regular trading hours. At the close of bar `t`, the target is `10,000 × ln(close[t+1] / close[t])` in basis points (bp). Both closes must be 15 minutes apart in the same session. An overnight price gap or missing bar cannot serve as a target. [Data access and snapshot details](REPRODUCE.md#obtain-the-market-data)

| Training | Validation | Test |
| --- | --- | --- |
| 2016–2022 | 2023–2024 | January 2025–September 2026 |
| Fit scalers, LSTM weights and TimesFM output heads | Select stopping epoch and context. For output adaptation, fit calibration in 2023 and select the method in 2024 | Compare forecasts at the same 10,889 target times over 437 sessions |

The LSTM uses 26 historical bars. The hybrid adds one-step variance, standardized shocks, fitted coefficients and a fallback indicator from GARCH-family models. Daily GARCH fits use the prior 100 sessions, then the variance updates as new bars close. TimesFM uses returns and historical covariates, a frozen backbone and 1,281 trainable output-head parameters. We score **return RMSE** so a model must predict the change in price, even when adjacent price levels are close. [Baseline design](check-in-2.md) · [Extension design](check-in-3.md)

## Held-out results

| Model and comparison | Test RMSE (bp) |
| --- | ---: |
| Zero-return control | 16.4054 |
| LSTM, market and session features | 16.4055 |
| G-LSTM, adding GARCH features | 16.4054 |
| G-TimesFM, 26-bar matched control | 16.7702 |
| G-TimesFM, 256 bars | 16.5403 |
| G-TimesFM, 256 bars with validation-selected calibration | 16.4056 |
| G-TimesFM, 256 bars with residual Ridge | 16.4052 |

LSTM figures are means of metrics over three seeds. TimesFM uses seed 42. In the matched context experiment both windows use the same 41,147 training origins. Extending G-TimesFM from 26 to 256 bars lowered its RMSE by **1.37%**. In the final output-head experiment, calibration lowered the 256-bar model's error another **0.81%**, with a fitted slope of zero. Ridge gave the lowest numerical test error, but its paired MSE difference against G-LSTM had a 95% trading-day bootstrap interval of **[−0.544, +0.755] bp²**. The experiment did not establish a reliable lead. [Matched context results](check-in-3-long-context.md) · [Calibration, Ridge and uncertainty](check-in-3-head-improvements.md)

## Failure analysis and next experiment

At the April 14, 2025, 10:45 a.m. New York forecast origin, G-LSTM predicted **+1.206 bp** and SPY returned **+1.125 bp**. On April 9 at 1:15 p.m. it also predicted a gain, **+1.689 bp**, but the return was **+420.038 bp**. The network captured the sign of that jump while missing nearly its entire magnitude. Across all 10,819 nonzero test returns, G-LSTM's direction accuracy averaged **50.33%**, compared with **51.15%** for always predicting the training-majority direction. [Example selection and regime breakdown](check-in-2.md)

The study covers one ETF and one forecast horizon. Reusing the same historical test dates for successive extensions limits the strength of small improvements. The next experiment would freeze these choices before evaluating a new chronological block. It would also score next-hour *realized variance* separately from the next signed return to test whether GARCH identifies larger moves even when their direction is difficult to predict. [Limitations of the final comparison](check-in-3-head-improvements.md)
