"""Load a trained single-step TimesFM 3 head onto the official PyTorch model.

Only row 4 is fine-tuned for MSE. Read the raw row directly: sorting the nine
old quantiles would change the trained point forecast. The other rows are not
adapted, so this checkpoint does not offer calibrated quantile forecasts.
"""
from pathlib import Path
import json
import os
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import torch
from timesfm3 import TimesFM3Forecaster

ROOT=Path(__file__).resolve().parents[1]


def load_finetuned(name,device='cpu'):
    if name not in ['T0_TimesFM','T1_G-TimesFM']:
        raise ValueError(name)
    model=TimesFM3Forecaster.from_pretrained(str(ROOT/'data/models/timesfm3'),
                local_files_only=True,device=device,per_core_batch_size=4).model
    head=np.load(ROOT/'data/models/check-in-3'/name/'head.npz')
    with torch.no_grad():
        model.output_head.weight[4].copy_(torch.from_numpy(head['weight']).to(device))
        model.output_head.bias[4].copy_(torch.as_tensor(float(head['bias'][0]),device=device))
    model.eval()
    return model


@torch.no_grad()
def predict(model,context_bps,past_covariates_scaled):
    device=next(model.parameters()).device
    target=torch.as_tensor(np.asarray(context_bps),dtype=torch.float32,device=device)
    cov=torch.as_tensor(np.asarray(past_covariates_scaled),dtype=torch.float32,device=device)
    if target.ndim==2:target=target[:,None,:]
    assert target.shape[-1]==26 and cov.shape[-1]==26
    return model.decode(target,horizon=1,past_only_covariates=cov)[:,0,0,4].cpu().numpy()


def main():
    import pandas as pd
    torch.set_num_threads(4)
    frame=pd.read_parquet(ROOT/'data/intermediate/spy_all_features.parquet')
    samples=pd.read_parquet(ROOT/'data/intermediate/samples.parquet')
    sc=json.loads((ROOT/'data/intermediate/scalers.json').read_text())
    bm=json.loads((ROOT/'data/results/run_manifest.json').read_text())
    val=samples[samples.split=='validation']
    chosen=val.iloc[np.linspace(0,len(val)-1,16,dtype=int)]
    rows=chosen.origin_row.to_numpy()[:,None]+np.arange(-25,1)
    report={}
    for name,key in [('T0_TimesFM','LSTM'),('T1_G-TimesFM','G-LSTM')]:
        cols=[c for c in bm['feature_sets'][key] if c!='return_bps']
        ix=[sc['features'].index(c) for c in cols]
        cov=((frame[cols].to_numpy()-np.array(sc['x_mean'])[ix])/np.array(sc['x_scale'])[ix]).astype(np.float32)
        model=load_finetuned(name)
        actual=predict(model,frame.return_bps.to_numpy(np.float32)[rows],cov[rows].transpose(0,2,1))
        saved=pd.read_parquet(ROOT/f'data/results/check-in-3/finetune/{name}_predictions.parquet').set_index('sample_id')
        expected=saved.loc[chosen.sample_id].predicted_return_bps.to_numpy()
        np.testing.assert_allclose(actual,expected,atol=.001,rtol=1e-4)
        report[name]={'passed':True,'max_abs_difference_bps':float(np.max(abs(actual-expected))),
                      'n':16,'backend':'official PyTorch CPU decode with reloaded trained head'}
        del model
    (ROOT/'data/results/check-in-3/finetune/checkpoint_reload_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
