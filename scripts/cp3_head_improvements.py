"""Fixed 256-bar calibration and residual Ridge experiments on cached TimesFM.

2016-22: learn heads/scalers; 2023: epoch/lambda selection and calibration;
2024: chronological method comparison; original test: frozen reporting only.
Prior experiments used these dates, so no split is advertised as a new holdout.
"""
from pathlib import Path
import copy, hashlib, json, os, time
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from cp3_evaluate import metrics
from cp3_long_context_evaluate import bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/results/check-in-3/head_improvements'
MODELS = ROOT/'data/models/check-in-3/head_improvements'
CACHE = ROOT/'data/intermediate/cp3_long_context'
OLD = ROOT/'data/results/check-in-3/long_context'
NAMES = ['T0_TimesFM', 'T1_G-TimesFM']
EXPECTED = 'bda19e9f8a784ee50d20fe7dc50826d5fce0fddea97b205257a569312aa42b67'
CONFIG = dict(lookback=256, seed=42, train_years='2016-2022', tuning_year=2023,
              comparison_year=2024, test_years='2025-2026-09-30',
              epochs=50, patience=5, learning_rate=1e-4, weight_decay=.01,
              batch_size=256, ridge_lambdas=[1.,100.,10000.],
              ridge_objective='mean squared residual error + lambda * sum(w**2)',
              ridge_inputs='1280 frozen hidden coordinates + historical scale and offset',
              calibration='OLS intercept and slope constrained to [0,1], fitted on 2023',
              lambda_selection='shared lambda minimizing mean T0/T1 2023 MSE; larger on tie',
              method_selection='mean T0/T1 2024 MSE among raw, calibration, ridge',
              refit_after_2024=False, test_used_for_selection=False)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')


def load_samples():
    assert sha(ROOT/'data/spy_15min_2016_2026.parquet') == EXPECTED
    frame = pd.read_parquet(ROOT/'data/intermediate/spy_all_features.parquet')
    samples = pd.read_parquet(ROOT/'data/intermediate/samples.parquet')
    manifest = json.loads((ROOT/'data/results/run_manifest.json').read_text())
    assert manifest['source_sha256'] == EXPECTED
    finite = np.isfinite(frame[manifest['feature_sets']['G-LSTM']].to_numpy()).all(1)
    ready = pd.Series(finite).rolling(256).sum().eq(256).to_numpy()
    samples = samples[ready[samples.origin_row]].reset_index(drop=True)
    raw = pd.read_parquet(ROOT/'data/spy_15min_2016_2026.parquet').set_index('ts_utc')
    matched = raw.loc[frame.ts_utc]
    for col in ['open','high','low','close','volume']:
        np.testing.assert_array_equal(frame[col],matched[col].to_numpy())
    y = np.log(raw.loc[samples.target_ts_utc,'close'].to_numpy()/raw.loc[samples.ts_utc,'close'].to_numpy())
    np.testing.assert_allclose(y,samples.target_return,rtol=0,atol=1e-14)
    samples['actual_return_bps'] = y*10000
    counts = samples.groupby('split').size().to_dict()
    assert counts == dict(train=41147,validation=12490,test=10889)
    save(OUT/'data_audit.json',dict(source_sha256=EXPECTED,counts=counts,
         counts_by_year=samples.groupby('year').size().to_dict(),raw_ohlcv_match=True,raw_labels_match=True))
    return samples


def cached(name, stage, samples):
    folder = CACHE/f'{name}_L256'/stage
    fp = json.loads((folder/'complete.json').read_text())
    assert fp['source_sha256'] == EXPECTED and fp['length'] == 256 and fp['variant'] == name
    assert fp['script_sha256'] == sha(ROOT/'scripts/cp3_long_context.py')
    assert fp['base_script_sha256'] == sha(ROOT/'scripts/cp3_finetune.py')
    assert fp['sample_ids_sha256'] == hashlib.sha256(samples.sample_id.to_numpy().tobytes()).hexdigest()
    h = np.load(folder/'hidden.npy',mmap_mode='r')
    st = np.load(folder/'stats.npy',mmap_mode='r')
    assert h.shape == (len(samples),1280) and st.shape == (len(samples),2)
    assert np.isfinite(h).all() and np.isfinite(st).all()
    return h,st


def train_raw(name,h,st,d,weight,bias):
    torch.manual_seed(42); torch.set_num_threads(4)
    x=torch.tensor(np.array(h)); s=torch.tensor(np.array(st)); y=torch.tensor(d.actual_return_bps.to_numpy(),dtype=torch.float32)
    tr=torch.from_numpy(np.flatnonzero(d.split.to_numpy()=='train'))
    tune=torch.from_numpy(np.flatnonzero(d.year.to_numpy()==2023))
    scale=y[tr].std(unbiased=False)
    head=torch.nn.Linear(1280,1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(weight[None]));head.bias.fill_(bias)
    def pred(ix):return head(x[ix]).flatten()*s[ix,0]+s[ix,1]
    opt=torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
    gen=torch.Generator().manual_seed(42);best=float('inf');waiting=0;history=[]
    for epoch in range(1,51):
        for ix in tr[torch.randperm(len(tr),generator=gen)].split(256):
            opt.zero_grad();loss=(((pred(ix)-y[ix])/scale)**2).mean();loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
        with torch.no_grad():
            train_mse=float(((pred(tr)-y[tr])**2).mean());tune_mse=float(((pred(tune)-y[tune])**2).mean())
        history.append(dict(epoch=epoch,train_mse=train_mse,tuning_2023_mse=tune_mse))
        if tune_mse<best-1e-6:best=tune_mse;best_epoch=epoch;state=copy.deepcopy(head.state_dict());waiting=0
        else:waiting+=1
        if waiting>=5:break
    head.load_state_dict(state)
    dest=MODELS/name;dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/'raw_head.npz',weight=head.weight.detach().numpy().ravel(),bias=head.bias.detach().numpy())
    save(dest/'raw_config.json',dict(CONFIG,best_epoch=best_epoch,epochs_run=epoch))
    pd.DataFrame(history).to_csv(OUT/f'{name}_training_history.csv',index=False)
    p=predict_raw(dest,h,st)
    with torch.no_grad():np.testing.assert_allclose(p,pred(torch.arange(len(d))).numpy(),atol=.001,rtol=1e-4)
    print('RAW TRAINED',name,best_epoch,epoch,flush=True)
    return p


def predict_raw(folder,h,st):
    a=np.load(folder/'raw_head.npz')
    return (np.asarray(h)@a['weight']+a['bias'][0])*st[:,0]+st[:,1]


def predict_ridge(path,h,st):
    a=np.load(path)
    x=(np.column_stack([h,st]).astype(np.float64)-a['mean'])/a['scale']
    return a['target_mean'].item()+x@a['weight']


def result(d,p,name,method,period):
    out=d.copy();out['predicted_return_bps']=np.asarray(p);out['model']=name;out['method']=method;out['period']=period
    assert np.isfinite(out.predicted_return_bps).all()
    return out


def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    # Written before fitting/selection or inspecting any new test scores.
    save(OUT/'protocol.json',CONFIG)
    samples=load_samples(); dev=samples[samples.split!='test'].reset_index(drop=True)
    tr=dev.split.to_numpy()=='train'; tune=dev.year.to_numpy()==2023; compare=dev.year.to_numpy()==2024
    y=dev.actual_return_bps.to_numpy();mu=float(y[tr].mean());cal_mu=float(y[tune].mean())
    assert tune.sum()==6226 and compare.sum()==6264
    with safe_open(ROOT/'data/models/timesfm3/model.safetensors',framework='numpy') as f:
        weight=f.get_tensor('output_head.weight')[4];bias=float(f.get_tensor('output_head.bias')[4])
    candidate_rows=[]; dev_predictions={}; ridge_predictions={}; checks={}
    for name in NAMES:
        h,st=cached(name,'development',dev); folder=MODELS/name
        raw=train_raw(name,h,st,dev,weight,bias);dev_predictions[name,'raw']=raw
        p=raw[tune].astype(float);yt=y[tune]
        slope=float(np.clip(np.mean((p-p.mean())*(yt-yt.mean()))/np.var(p),0.,1.))
        intercept=float(yt.mean()-slope*p.mean())
        save(folder/'calibration.json',dict(intercept_bps=intercept,slope=slope,n=int(tune.sum()),fit_year=2023))
        dev_predictions[name,'calibration']=intercept+slope*raw.astype(float)
        # All feature preprocessing is fit only on training origins.
        x=np.column_stack([h,st]).astype(np.float64)
        mean=x[tr].mean(0);scale=x[tr].std(0);scale[scale<1e-10]=1.
        x=(x-mean)/scale;xt=x[tr];target=y[tr]-mu
        gram=xt.T@xt/len(xt);rhs=xt.T@target/len(xt)
        max_residual=0.
        for lam in CONFIG['ridge_lambdas']:
            system=gram+lam*np.eye(gram.shape[0]);w=solve(system,rhs,assume_a='pos')
            relative=float(np.linalg.norm(system@w-rhs)/max(np.linalg.norm(rhs),1e-12));assert relative<1e-8
            max_residual=max(max_residual,relative)
            path=folder/f'ridge_{lam:g}.npz'
            np.savez(path,weight=w,mean=mean,scale=scale,target_mean=mu,regularization=lam)
            pred=mu+x@w;ridge_predictions[name,lam]=pred
            np.testing.assert_allclose(predict_ridge(path,h[tune][:8],st[tune][:8]),pred[tune][:8],atol=1e-10)
            candidate_rows.append(dict(model=name,regularization=lam,tuning_2023_mse=float(np.mean((y[tune]-pred[tune])**2))))
        checks[name]=dict(raw_saved_head_reload=True,ridge_saved_head_reload=True,ridge_max_relative_normal_equation_residual=max_residual)
        del x,xt,gram,h,st
        print('CALIBRATION AND RIDGE FIT',name,intercept,slope,flush=True)
    candidates=pd.DataFrame(candidate_rows);candidates.to_csv(OUT/'ridge_tuning.csv',index=False)
    scores=candidates.groupby('regularization').tuning_2023_mse.mean().sort_index(ascending=False)
    chosen_lambda=float(scores.idxmin())
    for name in NAMES:dev_predictions[name,'ridge']=ridge_predictions[name,chosen_lambda]
    rows=[]; predictions=[]
    for period,mask in [('tuning_2023',tune),('validation_2024',compare)]:
        for (name,method),p in dev_predictions.items():
            d=result(dev[mask],p[mask],name,method,period);predictions.append(d)
            rows.append(dict(model=name,method=method,period=period,**metrics(d)))
        for name,p in [('Zero return',0.),('Matched train mean',mu),('2023 mean',cal_mu)]:
            d=result(dev[mask],np.full(mask.sum(),p),name,'control',period);predictions.append(d)
            rows.append(dict(model=name,method='control',period=period,**metrics(d)))
    val=pd.DataFrame(rows);val.to_csv(OUT/'development_metrics.csv',index=False)
    method_scores=val[(val.period=='validation_2024')&val.model.isin(NAMES)].groupby('method').rmse_bps.apply(lambda v:float(np.mean(v**2)))
    selection=dict(ridge_lambda=chosen_lambda,ridge_2023_scores=scores.to_dict(),selected_method=method_scores.idxmin(),method_2024_mse=method_scores.to_dict(),test_used_for_selection=False,refit_after_selection=False)
    save(OUT/'selection.json',selection)
    print('LOCKED SELECTION',selection,flush=True)
    # Only after freezing all choices: report the two planned experiments and controls.
    test=samples[samples.split=='test'].reset_index(drop=True)
    for name in NAMES:
        h,st=cached(name,'test',test);folder=MODELS/name
        raw=predict_raw(folder,h,st);cal=json.loads((folder/'calibration.json').read_text())
        ps={'raw':raw,'calibration':cal['intercept_bps']+cal['slope']*raw.astype(float),
            'ridge':predict_ridge(folder/f'ridge_{chosen_lambda:g}.npz',h,st)}
        for method,p in ps.items():
            d=result(test,p,name,method,'test');predictions.append(d)
            rows.append(dict(model=name,method=method,period='test',**metrics(d)))
        del h,st
    for name,p in [('Zero return',0.),('Matched train mean',mu),('2023 mean',cal_mu)]:
        d=result(test,np.full(len(test),p),name,'control','test');predictions.append(d)
        rows.append(dict(model=name,method='control',period='test',**metrics(d)))
    all_predictions=pd.concat(predictions,ignore_index=True)
    all_predictions.to_parquet(OUT/'predictions.parquet',index=False)
    table=pd.DataFrame(rows);table.to_csv(OUT/'metrics.csv',index=False)
    paired=[]
    for period in ['validation_2024','test']:
        p=all_predictions[all_predictions.period==period]
        for name in NAMES:
            for method in ['calibration','ridge']:
                a=p[(p.model==name)&(p.method==method)]
                for bname,bmethod in [(name,'raw'),('Zero return','control'),('Matched train mean','control'),('2023 mean','control')]:
                    b=p[(p.model==bname)&(p.method==bmethod)]
                    paired.append(dict(period=period,**bootstrap(a,b,f'{name}/{method} minus {bname}/{bmethod}')))
    pd.DataFrame(paired).to_csv(OUT/'paired_bootstrap.csv',index=False)
    # CP2 scores are seed-averaged losses, never averaged predictions.
    ref=pd.read_parquet(ROOT/'data/results/predictions_all.parquet')
    ref=ref[ref.model.isin(['LSTM','G-LSTM','Train mean'])].copy()
    ref['actual_return_bps']=ref.target_return*10000;ref['predicted_return_bps']=ref.predicted_return*10000
    reference=[];reference_boot=[]
    for period,mask in [('validation_2024',ref.year==2024),('test',ref.split=='test')]:
        part=ref[mask]
        for (name,seed),d in part.groupby(['model','seed']):
            reference.append(dict(period=period,model=name,seed=seed,**metrics(d)))
        for name,baseline in zip(NAMES,['LSTM','G-LSTM']):
            b=part[part.model==baseline].copy();b['loss']=(b.actual_return_bps-b.predicted_return_bps)**2
            loss=b.groupby('sample_id').loss.mean()
            for method in ['calibration','ridge']:
                a=all_predictions[(all_predictions.period==period)&(all_predictions.model==name)&(all_predictions.method==method)]
                # Synthetic per-origin error preserves the mean seed loss for paired bootstrap.
                b=a.copy();b['predicted_return_bps']=b.actual_return_bps-np.sqrt(loss.loc[b.sample_id].to_numpy())
                reference_boot.append(dict(period=period,**bootstrap(a,b,f'{name}/{method} minus CP2 {baseline} seed-mean loss')))
    pd.DataFrame(reference).to_csv(OUT/'cp2_metrics_by_seed.csv',index=False)
    pd.DataFrame(reference_boot).to_csv(OUT/'cp2_paired_bootstrap.csv',index=False)
    assert sha(ROOT/'data/spy_15min_2016_2026.parquet')==EXPECTED
    save(OUT/'checks.json',checks)
    save(OUT/'completed.json',dict(selection=selection,source_sha256=EXPECTED,script_sha256=sha(__file__),seconds=time.perf_counter()-start,
         dependency_sha256={p:sha(ROOT/'scripts'/p) for p in ['cp3_evaluate.py','cp3_long_context_evaluate.py']},
         model_sha256={str(p.relative_to(ROOT)):sha(p) for p in MODELS.rglob('*') if p.is_file()}))
    print(table[table.period.isin(['validation_2024','test'])].to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
