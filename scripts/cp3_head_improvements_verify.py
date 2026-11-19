"""Verify saved adapters against fresh official PyTorch hidden states and decode."""
import json
import numpy as np
import pandas as pd
import torch
from timesfm3 import TimesFM3Forecaster
from cp3_head_improvements import ROOT, OUT, MODELS, CACHE, OLD, NAMES, sha, save, predict_ridge


def main():
    done=json.loads((OUT/'completed.json').read_text())
    assert done['script_sha256']==sha(ROOT/'scripts/cp3_head_improvements.py')
    assert done['source_sha256']==sha(ROOT/'data/spy_15min_2016_2026.parquet')
    for path,digest in done['model_sha256'].items():assert sha(ROOT/path)==digest
    torch.set_num_threads(4)
    model=TimesFM3Forecaster.from_pretrained(str(ROOT/'data/models/timesfm3'),local_files_only=True,device='cpu',per_core_batch_size=4).model
    model.eval()
    frame=pd.read_parquet(ROOT/'data/intermediate/spy_all_features.parquet')
    sc=json.loads((ROOT/'data/intermediate/scalers.json').read_text())
    predictions=pd.read_parquet(OUT/'predictions.parquet')
    canonical=pd.read_parquet(ROOT/'data/intermediate/samples.parquet')
    checks={};lam=done['selection']['ridge_lambda']
    for name in NAMES:
        config=json.loads((ROOT/f'data/models/check-in-3/long_context/{name}_L256/config.json').read_text())
        cols=config['columns'];ix=[sc['features'].index(c) for c in cols]
        cov=((frame[cols].to_numpy()-np.array(sc['x_mean'])[ix])/np.array(sc['x_scale'])[ix]).astype(np.float32)
        folder=MODELS/name;head=np.load(folder/'raw_head.npz');cal=json.loads((folder/'calibration.json').read_text())
        with torch.no_grad():
            model.output_head.weight[4].copy_(torch.from_numpy(head['weight']))
            model.output_head.bias[4].fill_(float(head['bias'][0]))
        for period in ['validation_2024','test']:
            d=predictions[(predictions.model==name)&(predictions.method=='raw')&(predictions.period==period)]
            expected=canonical[canonical.year==2024] if period=='validation_2024' else canonical[canonical.split=='test']
            np.testing.assert_array_equal(d.sample_id,expected.sample_id)
            chosen=d.iloc[np.linspace(0,len(d)-1,8,dtype=int)]
            rows=chosen.origin_row.to_numpy()[:,None]+np.arange(-255,1)
            target=torch.tensor(frame.return_bps.to_numpy(np.float32)[rows][:,None,:]);past=torch.tensor(cov[rows].transpose(0,2,1))
            with torch.no_grad():
                logits,aux=model.decode(target,horizon=1,past_only_covariates=past,return_aux_outputs=True)
            raw=logits[:,0,0,4].numpy()
            h=aux['__call__:transformer_output'][:,0,7,:].numpy()
            sigma=aux['revin_stats'][1][:,0,7].numpy()
            # The official decoded raw point includes the official trend restoration.
            offset=raw-(h@head['weight']+head['bias'][0])*sigma
            st=np.column_stack([sigma,offset])
            fresh={'raw':raw,'calibration':cal['intercept_bps']+cal['slope']*raw.astype(float),
                   'ridge':predict_ridge(folder/f'ridge_{lam:g}.npz',h,st)}
            for method,p in fresh.items():
                saved=predictions[(predictions.model==name)&(predictions.method==method)&(predictions.period==period)].set_index('sample_id').loc[chosen.sample_id]
                np.testing.assert_allclose(p,saved.predicted_return_bps,atol=.001,rtol=1e-4)
                key=f'{name}/{method}/{period}'
                checks[key]=dict(n=8,passed=True,max_abs_difference_bps=float(np.max(abs(p-saved.predicted_return_bps))))
                print(key,checks[key],flush=True)
    save(OUT/'official_reload_checks.json',checks)
    make_plot()


def make_plot():
    import matplotlib.pyplot as plt
    table=pd.read_csv(OUT/'metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    methods=['raw','calibration','ridge']
    for ax,period,title in zip(axes,['validation_2024','test'],['2024 method selection','2025-2026 test reporting']):
        d=table[table.period==period]
        for name,color in zip(NAMES,['#287c8e','#d68b33']):
            values=d[d.model==name].set_index('method').loc[methods,'rmse_bps']
            ax.plot(range(3),values,'o-',color=color,label=name)
        baseline=d[d.model=='Zero return'].rmse_bps.iloc[0]
        ax.axhline(baseline,color='gray',ls='--',label=f'Zero: {baseline:.6f}')
        ax.set(xticks=range(3),xticklabels=['Raw head','Calibration','Residual Ridge'],ylabel='RMSE (bp)',title=title)
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.suptitle('Fixed 256 bars; settings locked before test reporting',fontsize=11)
    fig.tight_layout();fig.savefig(ROOT/'visualizations/check-in-3/06_head_improvements.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
