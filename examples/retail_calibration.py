"""Historical promotion-response estimates; sales units are NOT HTTP requests."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import t

def load(path):
    parts=[]
    fields=['store_id','product_id','dt','discount','activity_flag','holiday_flag','hours_sale','hours_stock_status']
    for b in pq.ParquetFile(path).iter_batches(batch_size=65536,columns=fields):
        f=b.to_pandas()
        sales=np.stack(f.pop('hours_sale').to_numpy())[:,6:22]
        stock=np.stack(f.pop('hours_stock_status').to_numpy())[:,6:22]
        f['sales']=sales.sum(axis=1)
        f['stockfree']=(stock==0).all(axis=1)
        parts.append(f)
    f=pd.concat(parts,ignore_index=True)
    f['dt']=pd.to_datetime(f.dt)
    f['weekday']=f.dt.dt.weekday
    f['event']=(f.activity_flag==1)|(f.discount<.99)
    f['discount_bin']=pd.cut(f.discount,[-np.inf,.5,.7,.9,.99,np.inf],labels=['<=.5','(.5,.7]','(.7,.9]','(.9,.99]','>.99'])
    assert not f.duplicated(['store_id','product_id','dt']).any()
    assert (f.sales>=0).all() and f.sales.notna().all()
    return f

def main():
    p=argparse.ArgumentParser();p.add_argument('train',type=Path);p.add_argument('eval',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    tr=load(a.train);te=load(a.eval)
    cutoff=tr.dt.max()-pd.Timedelta(days=14)
    fit=tr[tr.dt<=cutoff]; val=tr[tr.dt>cutoff]
    assert fit.dt.max()<val.dt.min() and val.dt.max()<te.dt.min()
    keys=['store_id','product_id','weekday']
    baseline=fit[~fit.event & fit.stockfree & (fit.holiday_flag==0)].groupby(keys).sales.agg(['mean','size']).reset_index().rename(columns={'mean':'base','size':'n_base'})
    baseline=baseline[(baseline.n_base>=3)&(baseline.base>0)]
    def eligible(x):
        z=x[x.event & x.stockfree].merge(baseline,on=keys,how='inner')
        return z
    f=eligible(fit)
    by=['discount_bin','holiday_flag']
    ratios=f.groupby(by,observed=True)[['sales','base']].sum(); ratios['ratio']=ratios.sales/ratios.base
    glob=f.sales.sum()/f.base.sum()
    ratios.to_csv(a.out/'retail_fit_ratios.csv')
    results=[]
    for label,part in [('fit',fit),('validation',val),('evaluation',te)]:
        z=eligible(part).merge(ratios[['ratio']].reset_index(),on=by,how='left')
        z['ratio']=z.ratio.fillna(glob)
        z['pred']=z.base*z.ratio
        z['global_pred']=z.base*glob
        g=z.groupby(['store_id','dt']).agg(actual=('sales','sum'),baseline=('base','sum'),predicted=('pred','sum'),global_pred=('global_pred','sum'),n=('sales','size')).reset_index()
        g=g[(g.n>=10)&(g.baseline>=1)].copy()
        g['actual_ratio']=g.actual/g.baseline;g['predicted_ratio']=g.predicted/g.baseline
        g['global_ratio']=glob;g['split']=label
        results.append(g)
        print(label, len(part),part.dt.min(),part.dt.max(),'eligible',len(z),'store-days',len(g),flush=True)
    allg=pd.concat(results,ignore_index=True)
    allg.to_csv(a.out/'retail_store_day.csv',index=False)
    stats=[]
    for label,g in allg.groupby('split'):
        for name,col in [('no_event','baseline'),('global','global_pred'),('discount_holiday','predicted')]:
            stats.append(dict(split=label,model=name,n=len(g),wape=(g[col]-g.actual).abs().sum()/g.actual.sum(), ratio_mae=((g[col]-g.actual)/g.baseline).abs().mean(),bias=(g[col]-g.actual).sum()/g.actual.sum()))
    pd.DataFrame(stats).to_csv(a.out/'retail_forecast_metrics.csv',index=False)
    # Hash order, distinct stores; selection is independent of sales totals or forecast errors
    # except stock-free/baseline coverage eligibility. This is conditional observed sales, not latent demand.
    selected=allg[allg.split.isin(['evaluation','validation'])].copy()
    selected['hash']=[hashlib.sha256(f'BEAPAS-R2|{s}|{d.date()}'.encode()).hexdigest() for s,d in zip(selected.store_id,selected.dt)]
    selected=pd.concat([g.sort_values('hash').drop_duplicates('store_id').head(10) for _,g in selected.groupby('split')])
    selected=selected.sort_values(['split','hash']).reset_index(drop=True)
    selected['azure_seed']=list(range(200,210))*2
    selected.to_csv(a.out/'retail_selected.csv',index=False)
    manifest={'train_sha256':hashlib.file_digest(a.train.open('rb'),'sha256').hexdigest(),'eval_sha256':hashlib.file_digest(a.eval.open('rb'),'sha256').hexdigest(),'rows_train':len(tr),'rows_eval':len(te),'fit_end':str(cutoff.date()),'global_ratio':glob,'fit_eligible_product_days':len(f),'stores':int(tr.store_id.nunique()),'series':int(tr[['store_id','product_id']].drop_duplicates().shape[0]),'assumptions':'06:00-21:59 uncensored sales; normal nonholiday weekday baseline >=3 observations; event activity flag or discount <0.99; day-level metadata assumed available; not advance publication proof; not causal uplift or HTTP demand.'}
    (a.out/'retail_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(pd.DataFrame(stats).to_string(index=False)); print(selected[['split','store_id','dt','actual_ratio','predicted_ratio','n']].to_string(index=False))
if __name__=='__main__':main()
