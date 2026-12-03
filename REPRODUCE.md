# Reproducing the SPY experiments

Start at the repository root. The [two-minute demo](README.md#two-minute-demo) runs offline with standard Python. The three executed notebooks also contain their original results and can be opened directly on GitHub.

## Obtain the market data

The analysis uses a locally held Alpaca SPY OHLCV snapshot. If you have authorized access to the original file, place it at `data/spy_15min_2016_2026.parquet`. To request the same instrument, interval and dates with your own Alpaca historical-data entitlement, create a separate download environment.

```bash
python3.12 -m venv .venv-download
source .venv-download/bin/activate
python -m pip install alpaca-py pandas pyarrow python-dotenv
```

Set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` locally using the variable names in `.env.example`. The downloader reads these from the environment or the repository's `.env` file. In a fresh clone run:

```bash
python scripts/fetch_spy.py --symbol SPY --minutes 15 \
  --start 2016-01-01 --end 2026-09-30 --feed sip --adjustment all \
  --out data/spy_15min_2016_2026.parquet
deactivate
```

The recorded file contains **169,241 rows**. Its first and last bar starts are 2016-01-04 04:00 and 2026-09-30 19:45 in New York, including extended hours. The download command requests SIP and all adjustments. The original file does not record the feed or adjustment, and a new provider response or a different Parquet writer can change its bytes. Use a different output path if you already have the original file. [Alpaca historical bars](https://docs.alpaca.markets/us/reference/stockbars) · [Audit and provenance](check-in-1.md)

```bash
shasum -a 256 data/spy_15min_2016_2026.parquet
```

The published run used SHA-256 `bda19e9f8a784ee50d20fe7dc50826d5fce0fddea97b205257a569312aa42b67`. The baseline can process a compatible new download. The advanced scripts verify this exact snapshot, its sample counts and the feature caches before training. Report results from a different download as a new run. For readers without the frozen snapshot, the [offline demo](scripts/demo_calibration.py) reproduces the reported calibration comparison and the [executed extension notebook](scripts/03_timesfm_comparison.ipynb) shows the held-out evidence.

## Run the data audit

The historical audit has a separate [Python 3.9 environment](requirements.txt). With Python 3.9, from the repository root:

```bash
python3.9 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name spy-audit
jupyter-execute --kernel_name=spy-audit --timeout=-1 scripts/01_data_audit.ipynb
deactivate
```

The audit writes summaries and the data manifest under `data/reports/`. The baseline independently cleans the source file and can be run without this historical audit.

## Train and evaluate the LSTM baseline

Use Python 3.12 and the [baseline requirements](requirements-baseline.txt). The measured run used Python 3.12.14 on CPU. Running all cells trains and evaluates all four feature sets with seeds 42, 123 and 2026.

```bash
python3.12 -m venv .venv-baseline
source .venv-baseline/bin/activate
python -m pip install -r requirements-baseline.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name spy-baseline
jupyter-execute --kernel_name=spy-baseline --timeout=-1 scripts/02_lstm_garch_baseline.ipynb
deactivate
```

The [baseline notebook](scripts/02_lstm_garch_baseline.ipynb) generates features, sample indices and scalers under `data/intermediate/`, learned weights under `data/models/`, per-origin predictions and metrics under `data/results/`, and figures under `visualizations/`. Inspect `data/results/test_metrics_summary.csv` for the first model comparison. Keep these outputs for the extension.

## Train and evaluate the TimesFM extension

The recorded extension uses **Python 3.12.14 on Apple Silicon with Metal** for MLX representation extraction and PyTorch CPU for checkpoint verification. The full experiment created about 2.4 GB of intermediate data and 1.2 GB of model files in this run. Use a separate environment. The evaluation script records the Git revision of the official source tree at the path shown below.

```bash
python3.12 -m venv .venv-cp3
source .venv-cp3/bin/activate
mkdir -p data/vendor
git clone https://github.com/google-research/timesfm.git data/vendor/timesfm-official
git -C data/vendor/timesfm-official checkout --detach 918df02c9d366b2145bc5876135fa2131d3ed2a6
python -m pip install -r requirements-cp3.txt ./data/vendor/timesfm-official
python scripts/setup_cp3_checkpoint.py
python scripts/verify_cp3_setup.py
```

The setup script downloads and verifies the official PyTorch checkpoint at revision `43046b85ec22d584a13f8098c2ed39c889e129c2`. The verification step uses 16 validation origins and compares the two backends. With the original snapshot and baseline outputs in place, run these commands **in order**:

```bash
# Train both 26-bar output heads, reload checkpoints, then evaluate.
python scripts/cp3_finetune.py
python scripts/cp3_predict.py
python scripts/cp3_evaluate.py

# Compare 26, 128 and 256 bars. Score the selected window and its control.
python scripts/cp3_long_context.py
python scripts/cp3_long_context_evaluate.py

# Fit calibration and Ridge, score the fixed methods, then verify saved predictions.
python scripts/cp3_head_improvements.py
python scripts/cp3_head_improvements_verify.py
```

| Output directory under `data/results/check-in-3/` | What to inspect |
| --- | --- |
| `finetune/` | `metrics_summary.csv`, `paired_bootstrap.csv`, `checkpoint_reload_check.json` |
| `long_context/` | `selection.json`, `context_metrics.csv` |
| `head_improvements/` | `selection.json`, `metrics.csv`, `predictions.parquet`, `official_reload_checks.json` |

The [initial extension report](check-in-3.md), [window comparison](check-in-3-long-context.md) and [output-head report](check-in-3-head-improvements.md) include the measured results. The [offline demo](scripts/demo_calibration.py) uses the 2023 calibration coefficients and test-set means of `y`, `y²`, `p`, `p²` and `p·y` for each raw head. Here `y` is the observed return and `p` is the raw forecast in bp. Expanding `mean((y − a − b·p)²)` gives the full-test RMSE after taking the square root, without redistributing per-bar data.
