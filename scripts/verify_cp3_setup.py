"""Offline smoke check on validation inputs; does not evaluate the test set."""
from pathlib import Path
import gc
import importlib.metadata as metadata
import json
import os
import platform
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data/cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/cache/matplotlib"))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd


def main():
    checkpoint = ROOT / "data/models/timesfm3"
    scaling = json.loads((ROOT / "data/intermediate/scalers.json").read_text())
    manifest = json.loads((ROOT / "data/results/run_manifest.json").read_text())
    frame = pd.read_parquet(ROOT / "data/intermediate/spy_all_features.parquet")
    samples = pd.read_parquet(ROOT / "data/intermediate/samples.parquet")
    validation = samples[samples.split == "validation"]
    selected = validation.iloc[np.linspace(0, len(validation) - 1, 16, dtype=int)]
    contexts = [frame.iloc[int(i)-25:int(i)+1].return_bps.to_numpy(np.float32)
                for i in selected.origin_row]
    covariates = {}
    for name, source in [("TimesFM", "LSTM"), ("G-TimesFM", "G-LSTM")]:
        columns = [c for c in manifest["feature_sets"][source] if c != "return_bps"]
        indices = [scaling["features"].index(c) for c in columns]
        mean = np.array(scaling["x_mean"])[indices]
        scale = np.array(scaling["x_scale"])[indices]
        covariates[name] = [((frame.iloc[int(i)-25:int(i)+1][columns].to_numpy()
                             - mean) / scale).T.astype(np.float32)
                            for i in selected.origin_row]
    assert all(c.shape == (26,) and np.isfinite(c).all() for c in contexts)
    report = {"python": platform.python_version(),
              "versions": {p: metadata.version(p) for p in
                           ["timesfm", "torch", "mlx", "numpy", "pandas", "pyarrow",
                            "scipy", "scikit-learn", "matplotlib", "jupyterlab"]},
              "checkpoint_revision": json.loads((checkpoint / "download_manifest.json").read_text())["revision"],
              "sample_ids": selected.sample_id.tolist(), "split": "validation",
              "lookback": 26, "horizon": 1, "backends": {}}
    outputs = {}
    for backend in ["torch", "mlx"]:
        if backend == "torch":
            import torch
            torch.set_num_threads(4)
            from timesfm3 import TimesFM3Forecaster
            kwargs = {"device": "cpu", "per_core_batch_size": 4}
        else:
            import mlx.core as mx
            from timesfm3.mlx import TimesFM3Forecaster
            kwargs = {}
        start = time.perf_counter()
        model = TimesFM3Forecaster.from_pretrained(str(checkpoint), local_files_only=True, **kwargs)
        backend_report = {"load_seconds": time.perf_counter() - start, "variants": {}}
        outputs[backend] = {}
        for name, covs in covariates.items():
            start = time.perf_counter()
            result = list(model.predict_batch(contexts, horizon=1,
                          past_only_covariates=covs, return_quantiles=True,
                          make_positive=False, use_znorm=False,
                          use_symmetric_averaging=False))
            point = np.stack([r.forecast for r in result])
            quantiles = np.stack([r.quantiles for r in result])
            assert point.shape == (16, 1), point.shape
            assert quantiles.shape == (16, 1, 9), quantiles.shape
            assert np.isfinite(point).all() and np.isfinite(quantiles).all()
            assert np.all(np.diff(quantiles, axis=-1) >= -1e-6)
            outputs[backend][name] = (point, quantiles)
            backend_report["variants"][name] = {
                "seconds": time.perf_counter() - start,
                "point_shape": list(point.shape), "quantile_shape": list(quantiles.shape),
                "finite": True}
            print(backend, name, backend_report["variants"][name], flush=True)
        report["backends"][backend] = backend_report
        del model
        gc.collect()
    report["agreement"] = {}
    for name in covariates:
        a, aq = outputs["torch"][name]
        b, bq = outputs["mlx"][name]
        passed = bool(np.allclose(a, b, atol=.001, rtol=1e-4)
                      and np.allclose(aq, bq, atol=.001, rtol=1e-4))
        report["agreement"][name] = {"passed": passed,
            "max_point_abs_difference_bps": float(np.max(np.abs(a-b))),
            "max_quantile_abs_difference_bps": float(np.max(np.abs(aq-bq)))}
    destination = ROOT / "data/results/check-in-3/setup_verification.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["agreement"], indent=2), flush=True)
    assert all(v["passed"] for v in report["agreement"].values()), "Backend mismatch; inspect report"


if __name__ == "__main__":
    main()
