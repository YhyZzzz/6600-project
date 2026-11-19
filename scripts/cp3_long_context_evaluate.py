"""Evaluate the preregistered context comparison and verify saved heads on CPU."""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/results/check-in-3/long_context'
FIG = ROOT / 'visualizations/check-in-3'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'data/cache/matplotlib')
from cp3_evaluate import metrics


def bootstrap(a, b, label):
    a = a.set_index('sample_id').sort_index()
    b = b.set_index('sample_id').loc[a.index]
    np.testing.assert_allclose(a.actual_return_bps, b.actual_return_bps)
    delta = ((a.actual_return_bps-a.predicted_return_bps)**2
             - (b.actual_return_bps-b.predicted_return_bps)**2)
    daily = pd.DataFrame({'session': a.session, 'delta': delta}).groupby('session').delta.agg(['sum', 'count'])
    rng = np.random.default_rng(2026)
    ix = rng.integers(0, len(daily), (2000, len(daily)))
    draws = daily['sum'].to_numpy()[ix].sum(1) / daily['count'].to_numpy()[ix].sum(1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(comparison=label, mse_difference_bps2=delta.mean(), ci95_low=lo,
                ci95_high=hi, bootstrap_draws=2000, trading_days=len(daily))


def reload_check():
    """Compare all six trained heads with independent official PyTorch decode."""
    import torch
    from timesfm3 import TimesFM3Forecaster
    torch.set_num_threads(4)
    frame = pd.read_parquet(ROOT/'data/intermediate/spy_all_features.parquet')
    sc = json.loads((ROOT/'data/intermediate/scalers.json').read_text())
    model = TimesFM3Forecaster.from_pretrained(str(ROOT/'data/models/timesfm3'),
                local_files_only=True, device='cpu', per_core_batch_size=4).model
    model.eval()
    results = {}
    for path in sorted(OUT.glob('*_validation_predictions.parquet')):
        tag = path.name.removesuffix('_validation_predictions.parquet')
        folder = ROOT/'data/models/check-in-3/long_context'/tag
        config = json.loads((folder/'config.json').read_text())
        head = np.load(folder/'head.npz')
        length = config['lookback']; cols = config['columns']
        d = pd.read_parquet(path)
        d = d.iloc[np.linspace(0, len(d)-1, 8, dtype=int)]
        rows = d.origin_row.to_numpy()[:,None]+np.arange(1-length, 1)
        ix = [sc['features'].index(c) for c in cols]
        cov = ((frame[cols].to_numpy()-np.array(sc['x_mean'])[ix])/np.array(sc['x_scale'])[ix]).astype(np.float32)
        with torch.no_grad():
            model.output_head.weight[4].copy_(torch.from_numpy(head['weight']))
            model.output_head.bias[4].fill_(float(head['bias'][0]))
            p = model.decode(torch.tensor(frame.return_bps.to_numpy(np.float32)[rows][:,None,:]),
                    horizon=1, past_only_covariates=torch.tensor(cov[rows].transpose(0,2,1)))[:,0,0,4].numpy()
        np.testing.assert_allclose(p, d.predicted_return_bps, atol=.001, rtol=1e-4)
        results[tag] = dict(passed=True, n=len(d), max_abs_difference_bps=float(np.max(abs(p-d.predicted_return_bps))),
                           backend='official PyTorch CPU decode, reloaded trained head')
        print('RELOAD', tag, results[tag], flush=True)
    (OUT/'checkpoint_reload_check.json').write_text(json.dumps(results, indent=2)+'\n')


def main():
    assert (OUT/'completed.json').exists(), 'Wait for validation selection and selected test run'
    selection = json.loads((OUT/'selection.json').read_text())
    selected = selection['selected_lookback']
    origins = pd.read_parquet(ROOT/'data/intermediate/samples.parquet').set_index('sample_id')
    records = []; predictions = {}; paired = []
    for split in ['validation', 'test']:
        for path in sorted(OUT.glob(f'*_{split}_predictions.parquet')):
            d = pd.read_parquet(path)
            model = d.model.iloc[0]; length = int(d.lookback.iloc[0])
            assert d.sample_id.is_unique and (d.split == split).all()
            expected = origins[origins.split == split]
            np.testing.assert_array_equal(d.sample_id, expected.index)
            np.testing.assert_allclose(d.actual_return_bps, expected.target_return*10000, rtol=0, atol=1e-10)
            if split == 'test':
                assert selected != 26 and length in [26, selected], 'Unexpected test candidate'
            records.append(dict(model=model, lookback=length, split=split, **metrics(d),
                                prediction_correlation=np.corrcoef(d.actual_return_bps, d.predicted_return_bps)[0,1],
                                prediction_mean_bps=d.predicted_return_bps.mean(),
                                prediction_std_bps=d.predicted_return_bps.std(ddof=0),
                                prediction_second_moment=(d.predicted_return_bps**2).mean(),
                                minus_twice_target_prediction_product=-2*(d.actual_return_bps*d.predicted_return_bps).mean()))
            predictions[(model, length, split)] = d
        expected_lengths = [26,128,256] if split == 'validation' else ([26,selected] if selected != 26 else [])
        assert {(m,l) for m,l,s in predictions if s==split} == {
            (m,l) for m in ['T0_TimesFM','T1_G-TimesFM'] for l in expected_lengths}
        for model in ['T0_TimesFM', 'T1_G-TimesFM']:
            lengths = [128, 256] if split == 'validation' else ([selected] if selected != 26 else [])
            for length in lengths:
                result = bootstrap(predictions[model,length,split], predictions[model,26,split], f'{model}: {length} minus 26')
                paired.append(dict(split=split, selection_adjusted=False, **result))
    pd.DataFrame(records).to_csv(OUT/'context_metrics.csv', index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_context_bootstrap.csv', index=False)
    # Baseline reference uses the original CP2 seed-averaged metrics, not an ensemble.
    reference = pd.read_csv(ROOT/'data/results/check-in-3/finetune/metrics_summary.csv')
    reference[reference.model.isin(['Zero return','LSTM','G-LSTM'])].to_csv(OUT/'cp2_reference_metrics.csv', index=False)
    if selected != 26:
        extra = bootstrap(predictions['T1_G-TimesFM',selected,'test'], predictions['T0_TimesFM',selected,'test'],
                          f'T1 minus T0 at {selected} bars')
        (OUT/'selected_garch_bootstrap.json').write_text(json.dumps(extra, indent=2)+'\n')
    table = pd.DataFrame(records)
    plot_validation(table, reference)
    reload_check()
    print(table.to_string(index=False)); print(pd.DataFrame(paired).to_string(index=False))


def plot_validation(table, reference):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in [('T0_TimesFM','#287c8e'),('T1_G-TimesFM','#d68b33')]:
        d = table[(table.model==name)&(table.split=='validation')].sort_values('lookback')
        ax.plot(d.lookback, d.rmse_bps, marker='o', color=color, label=name)
        for row in d.itertuples():
            highest = table[(table.split=='validation')&(table.lookback==row.lookback)].rmse_bps.max()
            ax.annotate(f'{row.rmse_bps:.4f}', (row.lookback,row.rmse_bps),
                        xytext=(0, 8 if row.rmse_bps==highest else -16), textcoords='offset points', ha='center', fontsize=8)
    zero = reference[(reference.model=='Zero return')&(reference.split=='validation')].rmse_bps.iloc[0]
    ax.axhline(zero, color='gray', ls='--', label=f'Zero return ({zero:.4f})')
    ax.set(xlabel='Historical context (bars)', ylabel='Validation RMSE (bp)', xticks=[26,128,256],
           title='Matched origins, frozen TimesFM backbone, same head training')
    ax.legend(fontsize=8); ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG/'05_long_context_validation.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
