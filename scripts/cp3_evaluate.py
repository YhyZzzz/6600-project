"""Evaluate saved CP3 predictions with the CP2 protocol; generate evidence files."""
from pathlib import Path
import os
import json
import hashlib
import platform
import subprocess
import importlib.metadata as metadata

ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'data/cache/matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'data/results/check-in-3/finetune'
FIG=ROOT/'visualizations/check-in-3'
FIG.mkdir(parents=True,exist_ok=True)


def metrics(d):
    y=d.actual_return_bps.to_numpy();p=d.predicted_return_bps.to_numpy()
    error=y-p;nonzero=y!=0
    actual=d.close.to_numpy()*np.exp(y/10000)
    pred=d.close.to_numpy()*np.exp(p/10000)
    return dict(n=len(d),rmse_bps=np.sqrt(np.mean(error**2)),mae_bps=np.mean(abs(error)),
                r2_vs_zero=1-np.sum(error**2)/np.sum(y**2),
                direction_accuracy=np.mean(np.sign(y[nonzero])==np.sign(p[nonzero])),
                direction_n=int(nonzero.sum()),price_rmse_usd=np.sqrt(np.mean((actual-pred)**2)),
                prediction_std_ratio=np.std(p)/np.std(y))


def main():
    names=['T0_TimesFM','T1_G-TimesFM']
    trained=pd.concat([pd.read_parquet(OUT/f'{n}_predictions.parquet') for n in names],ignore_index=True)
    trained['seed']=42
    reference=pd.read_parquet(ROOT/'data/results/predictions_all.parquet')
    reference=reference[reference.model.isin(['Zero return','Train mean','LSTM','G-LSTM'])].copy()
    reference['actual_return_bps']=reference.target_return*10000
    reference['predicted_return_bps']=reference.predicted_return*10000
    target_samples=pd.read_parquet(ROOT/'data/intermediate/samples.parquet').set_index('sample_id')
    per_run=[]
    for (model,seed,split),d in pd.concat([reference,trained]).groupby(['model','seed','split']):
        assert d.sample_id.is_unique
        expected=target_samples[target_samples.split==split]
        d=d.set_index('sample_id').loc[expected.index].reset_index()
        np.testing.assert_allclose(d.actual_return_bps,expected.target_return*10000,atol=1e-10,rtol=0)
        per_run.append(dict(model=model,seed=seed,split=split,**metrics(d)))
    per_run=pd.DataFrame(per_run)
    per_run.to_csv(OUT/'metrics_by_run.csv',index=False)
    numeric=[c for c in per_run if c not in ['model','seed','split']]
    summary=per_run.groupby(['model','split'])[numeric].mean().reset_index()
    sd=per_run.groupby(['model','split']).rmse_bps.std().rename('rmse_seed_sd').reset_index()
    summary=summary.merge(sd,on=['model','split'])
    summary.to_csv(OUT/'metrics_summary.csv',index=False)
    # Independently reproduce the recorded CP2 aggregate results.
    old=pd.read_csv(ROOT/'data/results/test_metrics_summary.csv').set_index('model')
    for name in ['Zero return','Train mean','LSTM','G-LSTM']:
        row=summary[(summary.model==name)&(summary.split=='test')].iloc[0]
        np.testing.assert_allclose(row.rmse_bps,old.loc[name,'rmse_bps_mean'],atol=1e-10)
    all_test=pd.concat([reference[reference.split=='test'],trained[trained.split=='test']]).copy()
    all_test['loss']=(all_test.actual_return_bps-all_test.predicted_return_bps)**2
    losses=all_test.groupby(['sample_id','model']).loss.mean().unstack()
    sessions=target_samples.loc[losses.index,'session']
    pairs=[('T0_TimesFM','LSTM'),('T1_G-TimesFM','G-LSTM'),('T1_G-TimesFM','T0_TimesFM')]
    boot=[]
    for a,b in pairs:
        d=pd.DataFrame({'session':sessions,'delta':losses[a]-losses[b]})
        days=d.groupby('session').delta.agg(['sum','count'])
        rng=np.random.default_rng(2026)
        draws=rng.integers(0,len(days),size=(2000,len(days)))
        vals=days['sum'].to_numpy()[draws].sum(axis=1)/days['count'].to_numpy()[draws].sum(axis=1)
        lo,hi=np.quantile(vals,[.025,.975])
        boot.append(dict(comparison=f'{a} minus {b}',mse_difference_bps2=d.delta.mean(),
                         ci95_low=lo,ci95_high=hi,bootstrap_draws=2000))
    boot=pd.DataFrame(boot);boot.to_csv(OUT/'paired_bootstrap.csv',index=False)
    settings=json.loads((ROOT/'data/results/analysis_settings.json').read_text())
    all_test['regime']=pd.cut(all_test.trailing_vol_bps,[-np.inf,*settings['regime_thresholds_bps'],np.inf],labels=['low','middle','high'])
    for group,file in [('year','year_metrics.csv'),('regime','regime_metrics.csv')]:
        rows=[]
        for (model,seed,g),d in all_test.groupby(['model','seed',group],observed=True):
            rows.append(dict(model=model,seed=seed,group=str(g),**metrics(d)))
        pd.DataFrame(rows).drop(columns='seed').groupby(['model','group']).mean(numeric_only=True).reset_index().to_csv(OUT/file,index=False)
    examples=pd.read_csv(ROOT/'data/results/qualitative_examples.csv')
    # Use original example sample IDs, never select examples by new-model errors.
    if 'sample_id' in examples:
        cases=all_test[all_test.sample_id.isin(examples.sample_id)].copy()
    else:
        examples['ts_utc']=pd.to_datetime(examples.ts_utc,utc=True)
        cases=all_test[all_test.ts_utc.isin(examples.ts_utc)].copy()
    cases.to_csv(OUT/'case_comparison.csv',index=False)
    # Initial head predictions are retained as a diagnostic, not a new tuned variant.
    initial=[]
    for (model,split),d in trained.groupby(['model','split']):
        d=d.copy();d['predicted_return_bps']=d.initial_head_return_bps
        initial.append(dict(model=model,split=split,**metrics(d)))
    pd.DataFrame(initial).to_csv(OUT/'initial_head_metrics.csv',index=False)
    order=['Zero return','Train mean','LSTM','G-LSTM',*names]
    table=summary[summary.split=='test'].set_index('model').loc[order]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,metric,title in zip(axes,['rmse_bps','mae_bps'],['Test RMSE (bp)','Test MAE (bp)']):
        ax.bar(np.arange(len(order)),table[metric],color=['#9ca3af']*4+['#287c8e','#d68b33'])
        ax.set_xticks(np.arange(len(order)),['Zero','Mean','LSTM','G-LSTM','T0 FT','T1 FT'],rotation=20)
        ax.set_title(title);ax.set_ylim(bottom=0)
        for j,v in enumerate(table[metric]):ax.text(j,v,f'{v:.4f}',ha='center',va='bottom',fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'01_finetune_metrics.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3.5))
    ax.errorbar(boot.mse_difference_bps2,np.arange(3),xerr=np.array([
        boot.mse_difference_bps2-boot.ci95_low,boot.ci95_high-boot.mse_difference_bps2]),fmt='o',capsize=5)
    ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(np.arange(3),boot.comparison)
    ax.set_xlabel('Paired MSE difference (bp²), 95% trading-day bootstrap interval')
    fig.tight_layout();fig.savefig(FIG/'02_finetune_paired.png',dpi=160);plt.close(fig)
    histories={n:pd.read_csv(OUT/f'{n}_training_history.csv') for n in names}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(name,h) in zip(axes,histories.items()):
        ax.plot(h.epoch,np.sqrt(h.train_mse_bps2),label='Train')
        ax.plot(h.epoch,np.sqrt(h.validation_mse_bps2),label='Validation')
        ax.set(title=name,xlabel='Epoch',ylabel='RMSE (bp)');ax.legend()
    fig.tight_layout();fig.savefig(FIG/'03_finetune_training.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,file,title in zip(axes,['year_metrics.csv','regime_metrics.csv'],['Year','Past-volatility regime']):
        groups=pd.read_csv(OUT/file)
        for name in ['Zero return','LSTM','G-LSTM',*names]:
            subset=groups[groups.model==name].set_index('group')
            labels=['2025','2026'] if file.startswith('year') else ['low','middle','high']
            subset.index=subset.index.astype(str)
            ax.plot(labels,subset.loc[labels].rmse_bps,marker='o',label=name)
        ax.set(title=title,ylabel='Test RMSE (bp)')
    axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'04_finetune_groups.png',dpi=160);plt.close(fig)
    if len(cases):
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for ax,(sid,d) in zip(axes.flat,cases.groupby('sample_id',sort=True)):
            estimates=d.groupby('model').predicted_return_bps.mean()
            keys=['LSTM','G-LSTM',*names]
            truth=d.actual_return_bps.iloc[0]
            ax.bar(np.arange(5),[truth,*estimates.loc[keys]],color=['#454545','#9ca3af','#b8b8b8','#287c8e','#d68b33'])
            ax.set_xticks(np.arange(5),['Actual','LSTM','G-LSTM','T0 FT','T1 FT'],rotation=15)
            origin_time=pd.Timestamp(d.ts_et.iloc[0])+pd.Timedelta(minutes=15)
            ax.set(title=f'Origin: {origin_time.strftime("%Y-%m-%d %H:%M")} New York',ylabel='Return (bp)')
            ax.axhline(0,color='gray',linewidth=.5)
        fig.suptitle('Fixed CP2 illustrative cases (LSTM predictions averaged across seeds)')
        fig.tight_layout();fig.savefig(FIG/'05_finetune_cases.png',dpi=160);plt.close(fig)
    def sha(path):
        with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    manifest={'source_sha256':sha(ROOT/'data/spy_15min_2016_2026.parquet'),
        'checkpoint_revision':json.loads((ROOT/'data/models/timesfm3/download_manifest.json').read_text())['revision'],
        'official_git_commit':subprocess.check_output(['git','-C',str(ROOT/'data/vendor/timesfm-official'),'rev-parse','HEAD'],text=True).strip(),
        'python':platform.python_version(),
        'versions':{p:metadata.version(p) for p in ['timesfm','torch','mlx','numpy','pandas']},
        'training_config':json.loads((OUT/'config.json').read_text()),
        'script_hashes':{f:sha(ROOT/'scripts'/f) for f in ['cp3_finetune.py','cp3_evaluate.py']},
        'baseline_metrics_reproduced':True,'all_prediction_ids_matched':True,
        'training_summary':json.loads((OUT/'training_summary.json').read_text())}
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(table[['rmse_bps','mae_bps','r2_vs_zero','direction_accuracy']].to_string())
    print(boot.to_string(index=False))


if __name__=='__main__':main()
