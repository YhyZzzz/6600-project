# Check-in 3 — TimesFM Long-Context Evaluation

**Conclusion: longer context helps under this dataset, single-seed setup, and frozen-backbone output-head fine-tuning. The validation-selected 256-bar window reduces test RMSE by 1.16% for T0 and 1.37% for T1, but both still underperform zero return and the CP2 LSTM baseline.**

## Objective and predefined comparison

This experiment tests whether extending the historical window from 26 bars to 128 or 256 bars improves next-bar 15-minute return forecasts for T0 / TimesFM and T1 / G-TimesFM. A padded 26-bar window contains one 32-step patch; 128 and 256 bars provide four and eight patches. A full regular trading day contains 26 bars, so the longer windows cover approximately five and ten trading days, with the actual span affected by early closes and missing observations.

All configurations use the original `data/spy_15min_2016_2026.parquet`. The backbone, target, covariates, training-period scaler, optimizer, learning rate, seed, maximum epochs, and early-stopping rule match the preceding output-head experiment. **Only the original head's 1,281 parameters are trained; this is neither full-model fine-tuning nor LoRA.**

| Item | Configuration |
| --- | --- |
| Candidate windows | 26, 128, and 256 bars |
| Training | 2016–2022; 41,147 common forecast origins |
| Validation | 2023–2024; the original 12,490 origins |
| Test | 2025–2026-09-30; the original 10,889 origins |
| Optimization | AdamW; learning rate 1e-4; weight decay 0.01; batch size 256; gradient clipping 1.0 |
| Training budget | Seed 42; at most 50 epochs; patience 5; validation MSE selects the epoch |
| Window selection | Minimize mean T0/T1 validation MSE; choose the shorter window on a tie |
| Test rule | After recording the selection, test only the winning long window and the retrained 26-bar controls; if 26 bars wins, perform no additional test comparison |

A 256-bar context requires complete market and GARCH histories, excluding the earliest 221 training origins. All three windows and both models therefore use the same 41,147 training origins, including newly trained 26-bar controls. The direct control is consequently not the preceding result trained on 41,368 samples. Validation and test origins and labels remain unchanged.

Histories may cross earlier sessions, retaining CP2's session and gap indicators. Overnight changes are not treated as consecutive 15-minute returns. The target remains the next bar within the same session. Every input ends at the current forecast origin; extending the window does not introduce future market observations.

## Measured results

### Validation selects 256 bars

RMSE is measured in basis points (bp); lower is better.

| Historical window | Patches | T0 / TimesFM | T1 / G-TimesFM | Best epoch, T0 / T1 |
| --- | ---: | ---: | ---: | --- |
| 26 bars, retrained on common origins | 1 | 12.4004 | 12.3962 | 15 / 15 |
| 128 bars | 4 | 12.2455 | 12.2666 | 14 / 10 |
| **256 bars** | **8** | **12.2262** | **12.2441** | **10 / 10** |

Mean validation MSE across the two models is 153.7187, 150.2102, and 149.6983 bp² for the three windows, respectively. The predefined rule therefore selects **256 bars**. The selection is written to `selection.json` before extracting new test inputs.

Relative to 26 bars, 256 bars reduces validation RMSE by approximately **1.41% for T0 and 1.23% for T1**. Extending 128 to 256 bars provides only another **0.16% and 0.18%** reduction, indicating diminishing gains. Zero-return validation RMSE is **12.2022 bp**, which none of the windows beats. At both 128 and 256 bars, T1 has slightly higher validation error than T0; the GARCH benefit is not consistent across windows.

![Validation results by context length](visualizations/check-in-3/05_long_context_validation.png)

### Test confirmation

Every configuration is scored on the original 10,889 test origins. The 128-bar window is not evaluated on the test set, avoiding another window selection based on test performance.

| Model | Window | Test RMSE (bp) | Test MAE (bp) |
| --- | ---: | ---: | ---: |
| T0 / TimesFM, retrained on common origins | 26 | 16.8781 | 9.9794 |
| **T0 / TimesFM** | **256** | **16.6820** | **9.8204** |
| T1 / G-TimesFM, retrained on common origins | 26 | 16.7702 | 9.9449 |
| **T1 / G-TimesFM** | **256** | **16.5403** | **9.7979** |
| Zero return | — | 16.4054 | 9.7478 |
| CP2 LSTM, original mean of metrics over three seeds | 26 | 16.4055 | 9.7477 |
| CP2 G-LSTM, original mean of metrics over three seeds | 26 | 16.4054 | 9.7501 |

RMSE decreases by **0.1961 bp (1.16%)** for T0 and **0.2299 bp (1.37%)** for T1. At 256 bars, T1 is another **0.1417 bp** below T0. However, T1 is slightly worse on validation, indicating that the relative GARCH benefit varies across periods.

Paired squared-error differences at the same origins are resampled in whole-day groups over the **437 test trading days**, using 2,000 bootstrap draws:

| Comparison: first minus second | Mean MSE difference (bp²) | 95% trading-day bootstrap interval |
| --- | ---: | --- |
| T0: 256 minus 26 | -6.5804 | [-13.5209, -0.0864] |
| T1: 256 minus 26 | -7.6584 | [-11.9224, -4.5820] |
| At 256 bars: T1 minus T0 | -4.7071 | [-12.3464, -0.5778] |

All three intervals lie below zero, although the upper bound for T0's window comparison is close to zero. This supports lower error for these configurations and test dates; it does not replace stability checks across seeds or new periods.

### Why lower error does not establish a stronger forecasting signal

For T0 on validation, prediction standard deviation decreases from **2.5688 → 1.4934 → 1.2126 bp** as context increases from 26 → 128 → 256 bars. Correlation with observed returns is **0.0290 → 0.0318 → 0.0295**. Longer context mainly reduces excessive forecast amplitude; correlation does not improve consistently.

MSE decomposes as `E[y²] + E[p²] - 2E[yp]`. From 26 to 256 bars, T0's `E[p²]` falls from 6.8193 to 1.5118 bp², while `-2E[yp]` changes from -1.9426 to -0.9268 bp². The excess error relative to zero return shrinks, but the cross-product term does not contribute more error reduction. The evidence therefore favors reduced prediction noise over a strong newly learned directional signal. This is a behavioral diagnosis, not identification of an internal mechanism.

Test predictions also shrink: T0's standard deviation falls from 2.9709 to 1.8389 bp, and T1's from 2.9034 to 1.5300 bp. Yet the 256-bar prediction correlations remain **-0.0957 / -0.0420**, directional accuracies are **50.26% / 50.46%**, and R² relative to zero return remains negative. The results partly support short context as a limitation, but do not support longer context alone as a way to beat the baselines.

### Execution and checks

All six training runs completed and stopped early. Both 26-bar runs used 20 epochs; the 128-bar T0/T1 runs used 19/15; both 256-bar runs used 15. The validation table reports the restored best epochs.

Checks covered the original file hash, raw observations and labels, common training origins, input invariance to truncating future data, and equivalence between long-context extraction and official MLX full decoding. All six trained heads were reloaded into the official PyTorch CPU model on eight fixed validation inputs each. The maximum difference from saved predictions was **0.0000639 bp**, below the predefined tolerance of `atol=0.001 bp, rtol=1e-4`.

Representation extraction for the four long-context development runs and two 256-bar test runs took approximately **64.9 minutes** in total, excluding small-head optimization, official decoding checks, and file handling. The 26-bar runs reused verified frozen representations but retrained their heads. Per-run timings are stored in the cache directories' `timing.json` files.

## Reproduction

From the project root, using `.venv-cp3`:

```bash
python scripts/cp3_long_context.py --smoke
python scripts/cp3_long_context.py
python scripts/cp3_long_context_evaluate.py
```

Long-context representation extraction requires the local Metal GPU. Training reuses official MLX backbone modules and caches frozen representations. Each window is checked against official full decoding, including equivalence after changing the output head. The evaluation script also reloads all six trained heads into the official PyTorch CPU model to verify saved predictions.

- Configuration, data audit, epoch histories, per-origin predictions, selection, and evaluation: `data/results/check-in-3/long_context/`.
- Six output heads, input columns, and context configurations: `data/models/check-in-3/long_context/`.
- Frozen representation caches: `data/intermediate/cp3_long_context/`.
- Training log: `data/results/check-in-3/long_context/experiment.log`.
- Source SHA-256: `bda19e9f8a784ee50d20fe7dc50826d5fce0fddea97b205257a569312aa42b67`.

## Interpretation limits and Checkpoint 4

This is a limited window comparison with seed 42 for each configuration. Validation serves both early stopping and window selection, so its differences are selection evidence rather than independent confirmation. Paired trading-day bootstrap intervals describe uncertainty over these dates; they do not cover training-seed variation or adjust for dependence across days.

Extending context changes both the number of historical patches and the history used by official RevIN and detrending. The experiment identifies the effect of the complete window setting, not the isolated contribution of longer-range attention.

The original CP2 test set had already been inspected. Although test scores do not select the window here, this is follow-up confirmation on an existing test set rather than a fresh final evaluation. CP2 comparisons retain the original evaluation origins, but CP2 models are not retrained on this common training subset or given longer windows. Interpretation of the window effect should rely primarily on TimesFM's own matched 26-versus-long comparisons.

CP3 can fix the validation-selected **256 bars** as the improved configuration while retaining the 26-bar control. This experiment does not expand to still longer windows or continue tuning against the current test set.

Checkpoint 4 can select one direction: stability across seeds, parameter-efficient backbone adaptation, or a volatility-related prediction target. This experiment does not combine those changes with new features, losses, or architectures.
