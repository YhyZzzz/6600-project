# Check-in 3 — TimesFM Extension, Results, and Failure Analysis

## Scope and reproducible setup

This check-in extends the [Check-in 2 LSTM baseline](check-in-2.md) with **TimesFM 3.0, a pretrained time-series Transformer**. The task remains forecasting the **next within-session 15-minute log return** of SPY. The experiments test whether pretrained representations, GARCH inputs, and output adaptation improve forecasting accuracy. All results below are measured outputs.

- **Data:** the unchanged `data/spy_15min_2016_2026.parquet` snapshot. Training covers 2016–2022, validation covers 2023–2024, and testing covers 2025–September 2026. Every test comparison uses the same **10,889 forecast origins** as Check-in 2.
- **Models:** T0 / TimesFM uses return history and nine market covariates. T1 / G-TimesFM adds five GARCH features. The initial extension freezes the Transformer backbone and fine-tunes **1,281 parameters** in the single-step output head; it is not LoRA or full-model fine-tuning.
- **Evaluation:** return RMSE is the primary metric; lower is better. One basis point (bp) equals 0.0001 log-return units. CP2 neural results average metrics over three seeds; CP3 output-head training uses seed 42.
- **Matched comparisons:** the initial experiment uses 41,368 training origins. Longer windows require 41,147 common training origins, so their controls are retrained on that subset. Validation and test origins remain unchanged. Comparisons should use the control within each experimental step.

## 1. Results

### Step 1: Introduce TimesFM and test GARCH inputs

With the original **26-bar window**, both fine-tuned TimesFM variants underperform the CP2 LSTM and simple baselines.

| Model                   | Test RMSE (bp) | MAE (bp) |
| ----------------------- | -------------: | -------: |
| Zero return             |      16.405443 |   9.7478 |
| Train mean              |      16.405275 |   9.7472 |
| CP2 LSTM                |      16.405509 |   9.7477 |
| CP2 G-LSTM              |      16.405379 |   9.7501 |
| T0 / TimesFM, 26 bars   |      16.865794 |   9.9768 |
| T1 / G-TimesFM, 26 bars |      16.767308 |   9.9425 |

**Ablation:** T0 and T1 differ only in the GARCH feature bundle. Adding GARCH reduces test RMSE by **0.0985 bp**. The paired MSE difference, T1 minus T0, is **−3.3124 bp²**, with a 95% trading-day bootstrap interval of **[−7.5660, −0.1940]**. This supports an incremental benefit within this configuration, but neither model beats CP2. The comparison does not isolate individual GARCH features.

### Step 2: Extend the historical context

Comparing 26, 128, and 256 bars selects **256 bars** by the mean validation MSE across T0 and T1. Only the selected long window and the retrained 26-bar controls are evaluated on the test set.

| Model          | 26-bar control: test RMSE | 256 bars: test RMSE |  RMSE reduction |
| -------------- | ------------------------: | ------------------: | --------------: |
| T0 / TimesFM   |                   16.8781 |   **16.6820** | **1.16%** |
| T1 / G-TimesFM |                   16.7702 |   **16.5403** | **1.37%** |

**Longer context helps both models, but does not close the gap to the baselines.** At 256 bars, validation RMSE is 12.2262 bp for T0 and 12.2441 bp for T1. Moving from 128 to 256 bars provides only another 0.16% and 0.18% reduction, respectively. GARCH helps on the test set but slightly worsens validation performance at both longer windows, so its benefit is not consistent across periods.

### Step 3: Improve the output mapping at 256 bars

Two lightweight adaptations are compared: **shrinkage calibration**, which adjusts forecast bias and amplitude, and a **residual Ridge head**, which uses frozen TimesFM representations to predict a correction to the training mean.

For this step, 2023 selects the original head's stopping epoch, fits calibration, and selects Ridge regularization. The methods are compared on 2024, then frozen for testing. The original head is retrained under this narrower selection rule, explaining its small difference from Step 2.

| Output method                                 | T0 test RMSE (bp) |   T1 test RMSE (bp) |
| --------------------------------------------- | ----------------: | ------------------: |
| Original output head, retrained for this step |         16.687140 |           16.540303 |
| Shrinkage calibration                         |         16.445016 |           16.405603 |
| Residual Ridge                                |         16.406974 | **16.405201** |

Both adaptations bring errors close to the baselines. T1 Ridge has a test RMSE approximately **0.000308 bp below CP2 LSTM**. However, its paired MSE difference against CP2 G-LSTM is only **−0.005868 bp²**, with a 95% interval of **[−0.543761, 0.754983]**. The interval includes zero: **this tiny numerical advantage does not establish a reliable improvement.**

Two distinctions matter:

- **The validation rule selects calibration, not Ridge.** Ridge remains a planned comparison; its better test score is not used to change the selected method.
- **T1 calibration has a slope of zero.** It produces the constant 2023 mean return, so its improvement cannot be credited to a neural forecasting signal. A 2023-mean control is included because calibration uses labels from that year.

![Validation and test comparison of output adaptations](visualizations/check-in-3/06_head_improvements.png)

## 2. Failure analysis

### What improved and what remains unresolved

1. **Most improvement comes from suppressing noisy forecasts.** Longer context and stronger regularization reduce forecast amplitude. T1 Ridge's test prediction standard deviation is only **0.0928 bp**, its correlation with observed returns is approximately **0.00356**, and its direction accuracy is **50.24%**. Approaching the mean baseline is not evidence of a strong directional signal.
2. **Volatility information does not determine the next return's sign.** GARCH improves the initial matched comparison, but its benefit varies across windows and periods. A mismatch between pretrained representations and short-horizon financial returns remains a possible explanation; these experiments adapt the output rather than the backbone.
3. **Small rankings remain uncertain.** Intervals use 2,000 whole-trading-day bootstrap draws. They do not account for training-seed variation, dependence across days, or multiple comparisons. CP3 output-head training uses one seed; Ridge is deterministic given the frozen features.
4. **The evaluation is retrospective.** The 2024 period previously contributed to window selection, and the same test period has been inspected across experiments. Although each step locks its settings before test scoring, these are not fresh, untouched evaluation periods. Overlap between pretraining data and the evaluation period also cannot be ruled out.

**The main finding is that task adaptation, longer context, and output regularization progressively reduce error, but do not yet demonstrate stable predictive value beyond simple baselines.**

## Files and verification

- [TimesFM setup and training commands](REPRODUCE.md#train-and-evaluate-the-timesfm-extension) and [executed initial-results notebook](scripts/03_timesfm_comparison.ipynb).
- [Long-context experiment](check-in-3-long-context.md) and [calibration/Ridge experiment](check-in-3-head-improvements.md): detailed settings, checkpoint locations, and reproduction commands.
- `data/results/check-in-3/`: saved metrics, per-origin predictions, training logs, selection records, and paired intervals.

Verification includes the unchanged source checksum, label and sample alignment, training-only feature scaling, and reproduction of saved predictions through the official model. All tables are derived from saved experiment outputs. Codex assisted with implementation, execution, and drafting this report.
