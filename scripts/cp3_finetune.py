"""TimesFM 3 single-step output-head fine-tuning on the frozen SPY snapshot.

Uses the official pretrained MLX backbone. For context=26 / horizon=1 with
past-only covariates, the first horizon comes from the sole observed patch.
Causal attention means its embedding does not depend on appended masked
horizon patches. Cache that embedding once; train the original output-head
row 4 (first-step median) using MSE. Validate this optimization against the
official full decode before extracting any embeddings.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import time
import copy

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'data/cache/matplotlib')
import numpy as np
import pandas as pd
import torch
import mlx.core as mx
from timesfm3.mlx import TimesFM3Forecaster
from timesfm3.mlx import util

OUT = ROOT / 'data/results/check-in-3/finetune'
CACHE = ROOT / 'data/intermediate/cp3_embeddings'
CK = ROOT / 'data/models/timesfm3'
EXPECTED = 'bda19e9f8a784ee50d20fe7dc50826d5fce0fddea97b205257a569312aa42b67'
CONFIG = dict(seed=42, lookback=26, horizon=1, epochs=50, patience=5,
              learning_rate=1e-4, weight_decay=0.01, batch_size=256,
              extraction_batch_size=32, method='original_output_head_row_4_MSE',
              training_split='2016-2022', validation_split='2023-2024',
              test_split='2025-2026-09-30', trainable_parameters=1281)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')


def load_data():
    source = ROOT / 'data/spy_15min_2016_2026.parquet'
    assert digest(source) == EXPECTED, 'Original snapshot checksum changed'
    raw = pd.read_parquet(source).sort_values('ts_utc').reset_index(drop=True)
    frame = pd.read_parquet(ROOT / 'data/intermediate/spy_all_features.parquet')
    samples = pd.read_parquet(ROOT / 'data/intermediate/samples.parquet')
    scaling = json.loads((ROOT / 'data/intermediate/scalers.json').read_text())
    baseline = json.loads((ROOT / 'data/results/run_manifest.json').read_text())
    garch_cache = json.loads((ROOT / 'data/intermediate/garch_cache.json').read_text())
    assert baseline['source_sha256'] == garch_cache['source_sha256'] == EXPECTED
    # Independently match every cached regular-session OHLCV row to source.
    matched = raw.set_index('ts_utc').loc[frame.ts_utc]
    for c in ['open','high','low','close','volume']:
        np.testing.assert_array_equal(frame[c], matched[c].to_numpy())
    # Recompute every model label directly from the user-specified raw file.
    prices = raw.set_index('ts_utc').close
    origin = prices.loc[samples.ts_utc].to_numpy()
    target = prices.loc[samples.target_ts_utc].to_numpy()
    y = np.log(target / origin)
    np.testing.assert_allclose(y, samples.target_return, rtol=0, atol=1e-14)
    assert ((samples.target_ts_utc - samples.ts_utc) == pd.Timedelta('15min')).all()
    assert (samples.target_available_utc > samples.origin_available_utc).all()
    assert samples.sample_id.is_unique
    assert samples.groupby('split').size().to_dict() == {'train':41368,'validation':12490,'test':10889}
    # Market features reconstructed from source values and original calendar rows.
    previous = (frame.session == frame.session.shift()) & (frame.ts_utc.diff() == pd.Timedelta('15min'))
    returns = np.log(frame.close / frame.close.shift()).where(previous)
    rebuilt = dict(return_bps=returns.fillna(0)*10000,
                   range_bps=(frame.high-frame.low)/frame.close*10000,
                   close_open_bps=np.log(frame.close/frame.open)*10000,
                   log_volume=np.log1p(frame.volume),
                   volume_change=np.log1p(frame.volume).diff().where(previous,0),
                   trailing_vol_bps=returns.rolling(26,min_periods=10).std().fillna(0)*10000)
    for c, v in rebuilt.items():
        np.testing.assert_allclose(frame[c], v, rtol=1e-10, atol=1e-10)
        frame[c] = v
    samples['actual_return_bps'] = y * 10000
    audit = {'source':str(source.relative_to(ROOT)), 'source_sha256':EXPECTED,
             'raw_rows':len(raw), 'regular_rows':len(frame),
             'counts':samples.groupby('split').size().to_dict(),
             'raw_ohlcv_cache_match':True, 'labels_recomputed_from_raw':True,
             'market_features_recomputed':list(rebuilt),
             'garch_cache_source_match':True}
    return frame, samples, scaling, baseline, audit


def inputs(frame, samples, scaling, columns, ids):
    rows = samples.iloc[ids].origin_row.to_numpy()[:,None] + np.arange(-25,1)
    target = frame.return_bps.to_numpy(np.float32)[rows][:,None,:]
    index = [scaling['features'].index(c) for c in columns]
    cov = ((frame[columns].to_numpy() - np.array(scaling['x_mean'])[index])
           / np.array(scaling['x_scale'])[index]).astype(np.float32)
    return np.concatenate([target, cov[rows].transpose(0,2,1)],axis=1)


def embedding_fn(model):
    """Adapt official preprocessing to the single observed context patch."""
    def run(context):
        b,v,_ = context.shape
        values = mx.concatenate([mx.zeros((b,v,6)), context],axis=-1)
        masks = mx.broadcast_to(mx.arange(32)[None,None,:] < 6, values.shape)
        m,c,apply = model._detrend(values,masks,32)
        t = mx.arange(-31,1).astype(mx.float32)[None,None,:]/32
        values = mx.where(apply[...,None], values-(m[...,None]*t+c[...,None]),values)
        values = mx.where(masks,0.0,values)[:,:,None,:]
        masks = masks[:,:,None,:]
        _,mu,sigma = util.get_running_stats(values,masks)
        normalized = mx.where(masks,0.0,util.revin(values,mu,sigma))
        # All 64 future feature slots are masked for past-only covariates.
        vals = mx.concatenate([normalized,mx.zeros((b,v,1,64))],axis=-1)
        mask_cat = mx.concatenate([masks,mx.ones((b,v,1,64),dtype=mx.bool_)],axis=-1)
        z = mx.concatenate([vals,mask_cat.astype(mx.float32)],axis=-1)
        z = model.pre_transformer_resblock(z)
        z = model.transformer_stack(z,mx.zeros((b,v,1),dtype=mx.bool_))
        h = z[:,0,0,:]
        scale = sigma[:,0,0]
        offset = mu[:,0,0] + mx.where(apply[:,0],m[:,0]/32+c[:,0],0.0)
        return h,scale,offset
    return mx.compile(run)


def check_adapter(model, extract, x, weight, bias):
    h,s,o = map(np.array,extract(mx.array(x)))
    official = np.array(model.decode(mx.array(x[:,:1,:]),horizon=1,
                         past_only_covariates=mx.array(x[:,1:,:])))[:,0,0,4]
    cached = (h@weight+bias)*s+o
    np.testing.assert_allclose(cached,official,atol=.001,rtol=1e-4)
    # Verify the same equivalence after an actual output-head change.
    old = model.output_head.weight
    delta = np.random.default_rng(42).normal(0,1e-4,weight.shape).astype(np.float32)
    model.output_head.weight = old.at[4].add(mx.array(delta))
    model._compiled_forward = None  # MLX compiled inference captures frozen weights.
    changed = np.array(model.decode(mx.array(x[:,:1,:]),horizon=1,
                         past_only_covariates=mx.array(x[:,1:,:])))[:,0,0,4]
    np.testing.assert_allclose((h@(weight+delta)+bias)*s+o,changed,atol=.001,rtol=1e-4)
    model.output_head.weight = old
    model._compiled_forward = None
    return {'max_abs_difference_bps':float(np.max(np.abs(cached-official))),
            'changed_head_equivalence':True}


def extract_all(name,model,frame,samples,scaling,columns,weight,bias):
    folder = CACHE/name
    folder.mkdir(parents=True,exist_ok=True)
    fn = embedding_fn(model)
    ids = np.flatnonzero(samples.split.to_numpy()=='validation')
    ids = ids[np.linspace(0,len(ids)-1,16,dtype=int)]
    x = inputs(frame,samples,scaling,columns,ids)
    check = check_adapter(model,fn,x,weight,bias)
    # Deleting data after an origin cannot alter its constructed input.
    i = int(ids[0]); last = int(samples.iloc[i].origin_row)
    np.testing.assert_array_equal(inputs(frame,samples,scaling,columns,[i]),
                                  inputs(frame.iloc[:last+1],samples,scaling,columns,[i]))
    check['future_truncation_input_invariance'] = True
    save_json(OUT/f'{name}_adapter_check.json',check)
    fingerprint = {'source':EXPECTED,'columns':columns,'script_sha256':digest(__file__),
                   'revision':json.loads((CK/'download_manifest.json').read_text())['revision']}
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text()) == fingerprint
        return folder
    h = np.lib.format.open_memmap(folder/'hidden.npy',mode='w+',dtype='float32',shape=(len(samples),1280))
    stats = np.lib.format.open_memmap(folder/'stats.npy',mode='w+',dtype='float32',shape=(len(samples),2))
    start=time.perf_counter(); last_log=start
    bs=CONFIG['extraction_batch_size']
    for j in range(0,len(samples),bs):
        ids=np.arange(j,min(j+bs,len(samples)))
        z,s,o=map(np.array,fn(mx.array(inputs(frame,samples,scaling,columns,ids))))
        assert np.isfinite(z).all() and np.isfinite(s).all() and np.isfinite(o).all()
        h[ids]=z; stats[ids]=np.stack([s,o],axis=1)
        now=time.perf_counter()
        if now-last_log>25 or j+bs>=len(samples):
            print(f'{name}: embeddings {min(j+bs,len(samples))}/{len(samples)}, {now-start:.1f}s',flush=True)
            last_log=now
    h.flush();stats.flush()
    save_json(folder/'complete.json',fingerprint)
    return folder


def train(name,folder,samples,weight,bias,columns):
    torch.set_num_threads(4);torch.manual_seed(CONFIG['seed'])
    h=torch.from_numpy(np.load(folder/'hidden.npy').copy())
    stats=torch.from_numpy(np.load(folder/'stats.npy').copy())
    y=torch.tensor(samples.actual_return_bps.to_numpy(),dtype=torch.float32)
    ids={s:torch.from_numpy(np.flatnonzero(samples.split.to_numpy()==s)) for s in ['train','validation','test']}
    scale=float(y[ids['train']].std(unbiased=False))
    head=torch.nn.Linear(1280,1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(weight[None,:]));head.bias.fill_(float(bias))
    initial=copy.deepcopy(head.state_dict())
    def predict(index):
        return head(h[index]).flatten()*stats[index,0]+stats[index,1]
    with torch.no_grad():
        initial_val=float(torch.mean((predict(ids['validation'])-y[ids['validation']])**2))
    optimizer=torch.optim.AdamW(head.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    best=float('inf');best_epoch=0;wait=0;history=[];start=time.perf_counter()
    generator=torch.Generator().manual_seed(CONFIG['seed'])
    for epoch in range(1,CONFIG['epochs']+1):
        order=ids['train'][torch.randperm(len(ids['train']),generator=generator)]
        total=0.
        for ix in order.split(CONFIG['batch_size']):
            optimizer.zero_grad();p=predict(ix)
            loss=torch.mean(((p-y[ix])/scale)**2)
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step();total+=float(loss.detach())*len(ix)
        with torch.no_grad():
            val=float(torch.mean((predict(ids['validation'])-y[ids['validation']])**2))
            train_mse=float(torch.mean((predict(ids['train'])-y[ids['train']])**2))
        history.append(dict(epoch=epoch,train_mse_bps2=train_mse,validation_mse_bps2=val,
                            online_loss_scaled=total/len(order),seconds=time.perf_counter()-start))
        pd.DataFrame(history).to_csv(OUT/f'{name}_training_history.csv',index=False)
        if val<best-1e-6:
            best=val;best_epoch=epoch;best_state=copy.deepcopy(head.state_dict());wait=0
        else:wait+=1
        print(f'{name} epoch {epoch}: train RMSE={np.sqrt(train_mse):.6f}, val RMSE={np.sqrt(val):.6f}',flush=True)
        if wait>=CONFIG['patience']:break
    head.load_state_dict(best_state)
    assert not torch.equal(initial['weight'],best_state['weight'])
    modeldir=ROOT/'data/models/check-in-3'/name;modeldir.mkdir(parents=True,exist_ok=True)
    np.savez(modeldir/'head.npz',weight=head.weight.detach().numpy().flatten(),bias=head.bias.detach().numpy())
    torch.save({'head_state_dict':best_state,'config':CONFIG,'columns':columns,
                'source_sha256':EXPECTED,'best_epoch':best_epoch,'base_checkpoint':str(CK)},modeldir/'head.pt')
    rows=[]
    with torch.no_grad():
        for split in ['validation','test']:
            ix=ids[split];out=samples.iloc[ix.numpy()].copy()
            out['model']=name;out['predicted_return_bps']=predict(ix).numpy()
            out['predicted_return']=out.predicted_return_bps/10000
            out['initial_head_return_bps']=((h[ix]@torch.from_numpy(weight)+float(bias))*stats[ix,0]+stats[ix,1]).numpy()
            rows.append(out)
    pd.concat(rows).to_parquet(OUT/f'{name}_predictions.parquet',index=False)
    result=dict(best_epoch=best_epoch,epochs_run=epoch,initial_validation_rmse_bps=np.sqrt(initial_val),
                best_validation_rmse_bps=np.sqrt(best),trainable_parameters=1281,
                weight_change_l2=float(torch.linalg.vector_norm(best_state['weight']-initial['weight'])),
                training_seconds=time.perf_counter()-start,seed=42)
    save_json(OUT/f'{name}_training_summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frame,samples,scaling,baseline,audit=load_data()
    save_json(OUT/'data_audit.json',audit)
    config=dict(CONFIG,source_sha256=EXPECTED,checkpoint=json.loads((CK/'download_manifest.json').read_text())['revision'])
    save_json(OUT/'config.json',config)
    f=TimesFM3Forecaster.from_pretrained(str(CK),local_files_only=True)
    model=f.model
    weight=np.array(model.output_head.weight[4]);bias=float(np.array(model.output_head.bias[4]))
    summaries={}
    for name,key in [('T0_TimesFM','LSTM'),('T1_G-TimesFM','G-LSTM')]:
        columns=[c for c in baseline['feature_sets'][key] if c!='return_bps']
        if args.smoke:
            ids=np.arange(41368,41384)
            x=inputs(frame,samples,scaling,columns,ids)
            fn=embedding_fn(model)
            print(name,check_adapter(model,fn,x,weight,bias),flush=True)
            start=time.perf_counter()
            for _ in range(5):
                outputs=fn(mx.array(x));mx.eval(outputs)
            print('smoke seconds',time.perf_counter()-start,flush=True)
        else:
            folder=extract_all(name,model,frame,samples,scaling,columns,weight,bias)
            summaries[name]=train(name,folder,samples,weight,bias,columns)
            save_json(OUT/'training_summary.json',summaries)
    assert digest(ROOT/'data/spy_15min_2016_2026.parquet')==EXPECTED


if __name__=='__main__':main()
