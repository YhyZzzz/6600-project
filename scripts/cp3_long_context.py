"""Matched 26/128/256-bar validation experiment; test only the selected length.

Reuse frozen TimesFM weights, train only output-head row 4. All lengths use
the same 41,147 eligible training origins and 12,490 validation origins.
Select one shared context for T0/T1 by their mean validation MSE, then compare
that pair against matched 26-bar controls on the original test origins.
"""
from pathlib import Path
import argparse, copy, json, time
import numpy as np
import pandas as pd
import torch
import mlx.core as mx
from timesfm3.mlx import TimesFM3Forecaster, util
import cp3_finetune as base

ROOT=base.ROOT
OUT=ROOT/'data/results/check-in-3/long_context'
CACHE=ROOT/'data/intermediate/cp3_long_context'
MODELS=ROOT/'data/models/check-in-3/long_context'
LENGTHS=[26,128,256]
CONFIG={**base.CONFIG,'lookback_candidates':LENGTHS,
        'selection':'one shared length minimizing mean T0/T1 validation MSE',
        'selection_tie_break':'shorter length','extraction_batch_size':32}
CONFIG.pop('lookback')  # Each fitted model records its own context length.


def embedding_fn(model,length):
    padded=((length+31)//32)*32;n=padded//32;pad=padded-length
    def run(context):
        b,v,_=context.shape
        values=mx.concatenate([mx.zeros((b,v,pad)),context],axis=-1) if pad else context
        masks=mx.broadcast_to(mx.arange(padded)[None,None,:]<pad,values.shape)
        m,c,apply=model._detrend(values,masks,padded)
        t=mx.arange(-(padded-1),1).astype(mx.float32)[None,None,:]/padded
        values=mx.where(apply[...,None],values-(m[...,None]*t+c[...,None]),values)
        values=mx.where(masks,0.0,values).reshape(b,v,n,32)
        masks=masks.reshape(b,v,n,32)
        _,mu,sigma=util.get_running_stats(values,masks)
        norm=mx.where(masks,0.0,util.revin(values,mu,sigma))
        # Every channel is target/past-only, so all look-ahead slots are masked.
        z=mx.concatenate([norm,mx.zeros((b,v,n,64)),masks.astype(mx.float32),mx.ones((b,v,n,64))],axis=-1)
        z=model.pre_transformer_resblock(z)
        z=model.transformer_stack(z,mx.zeros((b,v,n),dtype=mx.bool_))
        return z[:,0,-1,:],sigma[:,0,-1],mu[:,0,-1]+mx.where(apply[:,0],m[:,0]/padded+c[:,0],0.0)
    return mx.compile(run)


def input_matrix(frame,scaling,columns):
    ix=[scaling['features'].index(c) for c in columns]
    cov=(frame[columns].to_numpy()-np.array(scaling['x_mean'])[ix])/np.array(scaling['x_scale'])[ix]
    return np.column_stack([frame.return_bps,cov]).astype(np.float32)


def windows(matrix,rows,length):
    return matrix[rows[:,None]+np.arange(1-length,1)].transpose(0,2,1)


def extract(model,matrix,samples,length,variant,stage,weight,bias):
    folder=CACHE/f'{variant}_L{length}'/stage;folder.mkdir(parents=True,exist_ok=True)
    fingerprint={'source_sha256':base.EXPECTED,'script_sha256':base.digest(__file__),
                 'base_script_sha256':base.digest(base.__file__),
                 'sample_ids_sha256':__import__('hashlib').sha256(samples.sample_id.to_numpy().tobytes()).hexdigest(),
                 'length':length,'variant':variant}
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text())==fingerprint
        return np.load(folder/'hidden.npy',mmap_mode='r'),np.load(folder/'stats.npy',mmap_mode='r')
    if length==26:
        old=CACHE.parent/'cp3_embeddings'/variant
        ids=samples.sample_id.to_numpy()
        h=np.load(old/'hidden.npy',mmap_mode='r')[ids]
        stats=np.load(old/'stats.npy',mmap_mode='r')[ids]
        np.save(folder/'hidden.npy',h);np.save(folder/'stats.npy',stats)
    else:
        fn=embedding_fn(model,length)
        # Check evenly spaced inputs; equivalence checks do not use labels.
        check_ids=np.linspace(0,len(samples)-1,8,dtype=int)
        check_x=windows(matrix,samples.iloc[check_ids].origin_row.to_numpy(),length)
        check=base.check_adapter(model,fn,check_x,weight,bias)
        row=int(samples.iloc[check_ids[0]].origin_row)
        np.testing.assert_array_equal(windows(matrix,np.array([row]),length),
                                      windows(matrix[:row+1],np.array([row]),length))
        check['future_input_truncation_passed']=True
        base.save_json(OUT/f'{variant}_L{length}_{stage}_equivalence.json',check)
        h=np.lib.format.open_memmap(folder/'hidden.npy',mode='w+',dtype='float32',shape=(len(samples),1280))
        stats=np.lib.format.open_memmap(folder/'stats.npy',mode='w+',dtype='float32',shape=(len(samples),2))
        start=time.perf_counter();last=start;bs=CONFIG['extraction_batch_size']
        rows=samples.origin_row.to_numpy()
        for j in range(0,len(samples),bs):
            z,s,o=map(np.array,fn(mx.array(windows(matrix,rows[j:j+bs],length))))
            assert np.isfinite(z).all() and np.isfinite(s).all() and np.isfinite(o).all()
            h[j:j+bs]=z;stats[j:j+bs]=np.column_stack([s,o])
            now=time.perf_counter()
            if now-last>=25 or j+bs>=len(samples):
                done=min(j+bs,len(samples))
                print(f'{variant} L{length} {stage}: {done}/{len(samples)}, elapsed={now-start:.1f}s',flush=True)
                base.save_json(OUT/'progress.json',{'variant':variant,'length':length,'stage':stage,'done':done,'total':len(samples),'seconds':now-start})
                last=now
        h.flush();stats.flush()
        base.save_json(folder/'timing.json',{'seconds':time.perf_counter()-start})
    base.save_json(folder/'complete.json',fingerprint)
    return h,stats


def fit(variant,length,h,stats,samples,weight,bias,columns):
    torch.set_num_threads(4);torch.manual_seed(42)
    h=torch.tensor(np.array(h));stats=torch.tensor(np.array(stats))
    y=torch.tensor(samples.actual_return_bps.to_numpy(),dtype=torch.float32)
    tr=torch.from_numpy(np.flatnonzero(samples.split.to_numpy()=='train'))
    va=torch.from_numpy(np.flatnonzero(samples.split.to_numpy()=='validation'))
    scale=y[tr].std(unbiased=False)
    head=torch.nn.Linear(1280,1)
    with torch.no_grad():head.weight.copy_(torch.from_numpy(weight[None]));head.bias.fill_(float(bias))
    def pred(ix):return head(h[ix]).flatten()*stats[ix,0]+stats[ix,1]
    opt=torch.optim.AdamW(head.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    gen=torch.Generator().manual_seed(42);best=float('inf');waiting=0;hist=[]
    for epoch in range(1,CONFIG['epochs']+1):
        for ix in tr[torch.randperm(len(tr),generator=gen)].split(CONFIG['batch_size']):
            opt.zero_grad();loss=(((pred(ix)-y[ix])/scale)**2).mean();loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
        with torch.no_grad():
            train_mse=float(((pred(tr)-y[tr])**2).mean());val_mse=float(((pred(va)-y[va])**2).mean())
        hist.append({'epoch':epoch,'train_mse_bps2':train_mse,'validation_mse_bps2':val_mse})
        if val_mse<best-1e-6:best=val_mse;best_epoch=epoch;state=copy.deepcopy(head.state_dict());waiting=0
        else:waiting+=1
        if waiting>=CONFIG['patience']:break
    head.load_state_dict(state)
    tag=f'{variant}_L{length}';dest=MODELS/tag;dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/'head.npz',weight=head.weight.detach().numpy().ravel(),bias=head.bias.detach().numpy())
    base.save_json(dest/'config.json',dict(CONFIG,lookback=length,columns=columns,best_epoch=best_epoch))
    pd.DataFrame(hist).to_csv(OUT/f'{tag}_training_history.csv',index=False)
    with torch.no_grad():
        result=samples.iloc[va.numpy()].copy();result['predicted_return_bps']=pred(va).numpy()
    result['model']=variant;result['lookback']=length
    result.to_parquet(OUT/f'{tag}_validation_predictions.parquet',index=False)
    p=result.predicted_return_bps.to_numpy();actual=result.actual_return_bps.to_numpy()
    summary={'model':variant,'lookback':length,'best_epoch':best_epoch,'epochs_run':epoch,
             'n_train':len(tr),'n_validation':len(va),'rmse_bps':np.sqrt(np.mean((actual-p)**2)),
             'mae_bps':np.mean(abs(actual-p)),'mse_bps2':np.mean((actual-p)**2),
             'prediction_correlation':np.corrcoef(actual,p)[0,1]}
    print('TRAINED',summary,flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frame,samples,scaling,baseline,audit=base.load_data()
    allcols=baseline['feature_sets']['G-LSTM']
    finite=np.isfinite(frame[allcols].to_numpy()).all(1)
    ready=pd.Series(finite).rolling(max(LENGTHS)).sum().eq(max(LENGTHS)).to_numpy()
    matched=samples[ready[samples.origin_row]].copy()
    development=matched[matched.split!='test'].reset_index(drop=True)
    assert development.groupby('split').size().to_dict()=={'train':41147,'validation':12490}
    assert len(matched[matched.split=='test'])==10889
    audit['matched_counts']=matched.groupby('split').size().to_dict()
    audit['removed_training_origins']=221
    base.save_json(OUT/'data_audit.json',audit)
    base.save_json(OUT/'config.json',CONFIG)
    model=TimesFM3Forecaster.from_pretrained(str(base.CK),local_files_only=True).model
    weight=np.array(model.output_head.weight[4]);bias=float(np.array(model.output_head.bias[4]))
    variants=[('T0_TimesFM','LSTM'),('T1_G-TimesFM','G-LSTM')]
    records=[]
    for length in LENGTHS:
        for variant,key in variants:
            cols=[c for c in baseline['feature_sets'][key] if c!='return_bps']
            matrix=input_matrix(frame,scaling,cols)
            if args.smoke:
                val=development[development.split=='validation'].iloc[:8]
                x=windows(matrix,val.origin_row.to_numpy(),length)
                fn=embedding_fn(model,length)
                print(variant,length,base.check_adapter(model,fn,x,weight,bias),flush=True)
                start=time.perf_counter()
                for _ in range(3):mx.eval(fn(mx.array(x)))
                print('three batches seconds',time.perf_counter()-start,flush=True)
                continue
            h,st=extract(model,matrix,development,length,variant,'development',weight,bias)
            records.append(fit(variant,length,h,st,development,weight,bias,cols))
            pd.DataFrame(records).to_csv(OUT/'validation_summary.csv',index=False)
    if args.smoke:return
    table=pd.DataFrame(records)
    scores=table.groupby('lookback').mse_bps2.mean().sort_index()
    chosen=int(scores.idxmin())
    selection={'selected_lookback':chosen,'criterion':'mean validation MSE across T0/T1',
               'scores_bps2':scores.to_dict(),'test_used_for_selection':False,
               'candidates':LENGTHS,'shared_training_origins':41147}
    # This record is written before extracting or evaluating any new test inputs.
    base.save_json(OUT/'selection.json',selection)
    print('VALIDATION SELECTION',selection,flush=True)
    if chosen!=26:
        test=matched[matched.split=='test'].reset_index(drop=True)
        for length in [26,chosen]:
            for variant,key in variants:
                cols=[c for c in baseline['feature_sets'][key] if c!='return_bps']
                matrix=input_matrix(frame,scaling,cols)
                h,st=extract(model,matrix,test,length,variant,'test',weight,bias)
                head=np.load(MODELS/f'{variant}_L{length}'/'head.npz')
                p=(np.array(h)@head['weight']+head['bias'][0])*st[:,0]+st[:,1]
                result=test.copy();result['predicted_return_bps']=p;result['model']=variant;result['lookback']=length
                result.to_parquet(OUT/f'{variant}_L{length}_test_predictions.parquet',index=False)
    assert base.digest(ROOT/'data/spy_15min_2016_2026.parquet')==base.EXPECTED
    base.save_json(OUT/'completed.json',{'selection':selection,'source_sha256':base.EXPECTED,
                   'script_sha256':base.digest(__file__),'base_script_sha256':base.digest(base.__file__)})


if __name__=='__main__':main()
