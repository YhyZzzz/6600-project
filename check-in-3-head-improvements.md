# Check-in 3 — Prediction Calibration and Residual Ridge Heads

**Both experiments are complete. Output adaptation substantially narrows the gap to simple baselines. T1 Ridge has a slightly lower test RMSE numerically, but the difference interval includes zero, so a reliable advantage is not established. The predefined validation rule selects calibration; Ridge is not substituted based on test results.**

## Data and chronological protocol

The experiment continues to use `data/spy_15min_2016_2026.parquet`, a fixed 256-bar context, the next within-session return target, the original features, and a frozen TimesFM backbone. It reuses the verified representation caches from the long-context experiment.

| Period | Samples | Role in this experiment |
| --- | ---: | --- |
| 2016–2022 | 41,147 | Train the original head and Ridge; fit Ridge feature scaling and estimate the training mean |
| 2023 | 6,226 | Select the original head's epoch; fit calibration; select shared Ridge regularization |
| 2024 | 6,264 | Compare raw, calibration, and Ridge; select one common method for T0/T1 |
| 2025–2026-09-30 | 10,889 | Report test results after locking all settings, with no further fitting or selection |

The preceding long-context heads used all of 2023–2024 for epoch selection. Here, the small heads are retrained from the official output weights, using only 2023 for early stopping. T0's best epoch is 15 and T1's is 10. The optimizer, learning rate, batch size, seed 42, patience 5, and other training settings are unchanged. T0 raw test RMSE is now 16.687140 rather than 16.681988 because of the epoch-selection rule; the current raw head is the appropriate direct control.

The 2023 period is used for tuning and calibration, so its fitted scores are not independent validation results. In this experiment, 2024 is reserved for method comparison, but it previously contributed to window selection; the original test set has also already been inspected. This is follow-up research on historical data, not a fresh validation or final test period.

## Experiment A: Shrinkage calibration

For prediction `p` from the retrained original head, fit `a + b*p`. Fit least squares with an intercept on 2023, constrain `b` to `[0,1]`, and recompute the intercept for that slope. The constraint is fixed in advance: the experiment tests reductions in forecast amplitude and bias, not reversal of forecast direction.

| Model | Intercept a (bp) | Slope b | Interpretation |
| --- | ---: | ---: | --- |
| T0 | 0.153110 | 0.197730 | Retains approximately 19.8% of the original prediction variation |
| T1 | 0.211215 | **0** | **Exactly the 2023 mean return; the neural forecast contributes nothing** |

These parameters differ from the earlier diagnostic slopes computed over the full validation period: calibration now uses only 2023, and the original head's epoch-selection period has also been restricted.

Because calibration uses 2023 labels, a separate 2023-mean control distinguishes model information from the benefit of using a more recent mean. T1 calibration matches this control at every origin and cannot be presented as an incremental neural-model contribution.

## Experiment B: Strongly regularized residual Ridge

The input consists of 1,280 frozen backbone coordinates plus the official historical scale and reconstruction offset, giving 1,282 features. Features are standardized using training-period statistics only, and returns are predicted directly in bp:

```text
prediction = training_mean + standardized_features @ weight
objective  = mean((target - prediction)^2) + lambda * sum(weight^2)
```

The original output head's scale-and-offset reconstruction is not imposed again. The correction can approach zero, naturally recovering the training mean. A deterministic regularized linear solver is used rather than adding a nonlinear MLP.

The predefined grid is `lambda ∈ {1, 100, 10000}`. Mean T0/T1 MSE on 2023 selects the shared value **100**. This lambda applies to **mean** squared loss; implementations using a sum of squared losses require a sample-count conversion. All three candidates are saved, but only the selected lambda is scored on the test set.

## Validation and test results

All RMSE values are in bp; lower is better. Six decimal places expose differences near the baselines, not equivalent statistical precision.

| Model | Method | 2024 validation RMSE | Test RMSE |
| --- | --- | ---: | ---: |
| T0 | Original head, retrained for this experiment | 11.478482 | 16.687140 |
| T0 | Calibration | **11.455275** | 16.445016 |
| T0 | Residual Ridge | 11.458915 | 16.406974 |
| T1 | Original head, retrained for this experiment | 11.494174 | 16.540303 |
| T1 | Calibration = 2023 mean | 11.463364 | 16.405603 |
| T1 | Residual Ridge | **11.461261** | **16.405201** |
| Control | Zero return | 11.462463 | 16.405443 |
| Control | Mean of the common training samples | 11.462348 | 16.405290 |

Method selection uses the mean 2024 MSE across both models: **131.935803** for raw, **131.316020** for calibration, and **131.333611** for Ridge, in bp². The shared winner is therefore **calibration**. This selection is written to `selection.json` before reading test caches and computing test scores, with no subsequent refitting. Both planned experiments retain their test results; neither is hidden because the other performs better.

Original CP2 test baselines remain means of metrics over seeds, not prediction ensembles:

| CP2 baseline | Test RMSE (bp) |
| --- | ---: |
| LSTM | 16.405509 |
| G-LSTM | 16.405379 |
| Train mean | 16.405275 |

T1 Ridge is numerically lower than LSTM by approximately **0.000308 bp**, G-LSTM by **0.000179 bp**, and the original training mean by **0.000074 bp**. These differences are extremely small; decimal-place rankings alone do not establish an advantage.

![Calibration and output-head comparison](visualizations/check-in-3/06_head_improvements.png)

## Paired uncertainty and behavioral diagnosis

The test period's 437 trading days are resampled as whole-day groups using 2,000 draws. Negative MSE differences favor the first model. For CP2 neural comparisons, losses are averaged across seeds at each origin; predictions are not averaged.

| Test comparison | MSE difference (bp²) | 95% trading-day bootstrap interval |
| --- | ---: | --- |
| T0 calibration minus CP2 LSTM | 1.297825 | [-0.334317, 4.221144] |
| T0 Ridge minus CP2 LSTM | 0.048069 | [-0.687191, 1.057492] |
| T1 calibration minus CP2 G-LSTM | 0.007317 | [-0.496232, 0.733925] |
| T1 Ridge minus CP2 G-LSTM | -0.005868 | [-0.543761, 0.754983] |
| T1 Ridge minus Zero return | -0.007956 | [-0.101056, 0.066934] |
| T1 Ridge minus common-training-sample mean | -0.002919 | [-0.087577, 0.068082] |

Every interval above includes zero. T0 calibration and Ridge have test improvement intervals below zero relative to their own raw control, but that does not establish superiority to simple baselines. Full validation and test intervals are saved in the results directory.

The main behavioral change remains reduced prediction amplitude:

- T0 test prediction standard deviation falls from **1.8516** for raw to **0.3661** for calibration and **0.0747 bp** for Ridge.
- T1 falls from **1.5300** for raw to **0** for calibration and **0.0928 bp** for Ridge.
- T1 Ridge has prediction correlation of only **0.00356** and directional accuracy of approximately **50.24%**. Its neural correction is nonzero, but reliable incremental forecasting ability is not established.

The supported conclusion is: **regularization and calibration largely correct the original head's excessive forecasts; T1 Ridge has a tiny numerical lead, but this experiment does not demonstrate a reliable advantage over the baselines.** The validation-selected calibration method also fails to beat the corresponding CP2 baselines on the test set. The best test result is not relabeled as the validation winner.

## Saved artifacts, verification, and reproduction

Activate `.venv-cp3` from the project root, then run:

```bash
python scripts/cp3_head_improvements.py
python scripts/cp3_head_improvements_verify.py
```

- Protocol, lambda search, epoch histories, per-origin predictions, metrics, bootstrap results, and logs: `data/results/check-in-3/head_improvements/`.
- Both original heads, calibration coefficients, three Ridge candidates per model, and configurations: `data/models/check-in-3/head_improvements/`.
- Ridge files contain feature means, scales, regression coefficients, the target mean, and lambda. They can be reloaded independently and combined with the original TimesFM backbone for prediction.
- The source SHA-256 remains `bda19e9f8a784ee50d20fe7dc50826d5fce0fddea97b205257a569312aa42b67`.

Checks cover raw OHLCV, labels, cache source hashes, cached sample ordering, and backbone-extraction code fingerprints. Ridge normal-equation relative residuals are below 1e-8, and reloaded parameters reproduce predictions. Official PyTorch full decoding and newly computed hidden representations are also checked on eight fixed 2024 validation origins and eight test origins per model, for raw, calibration, and Ridge: **96 prediction comparisons**. The maximum difference is approximately **0.0000402 bp**, below the predefined `atol=0.001 bp, rtol=1e-4` tolerance.

Fitting and metric computation using existing caches take approximately **4.2 seconds**. This excludes the earlier roughly one-hour representation extraction and the current official-model reload checks. It is not the training time for the full TimesFM backbone.

## Work reserved for CP4

This experiment does not expand the lambda grid, context search, or test-driven tuning. T1 Ridge remains a candidate to validate, not a confirmed best model. The next stage can pursue chronological stability evaluation or parameter-efficient backbone adaptation. If recent-history training or rolling updates are introduced, simple baselines and LSTM should receive the same data and update opportunities.

The original output head uses one seed, while Ridge is deterministic given the fixed representations. Trading-day bootstrap does not cover seed variation, dependence across days, or selection effects from repeatedly inspecting the test set across experiments. Calibration also uses additional 2023 labels; its comparison with Ridge, fitted only on the training period, is not an architecture comparison with identical amounts of supervised data.
