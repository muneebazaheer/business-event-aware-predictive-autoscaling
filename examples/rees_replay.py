"""Daily paired 110-min simulations with REES46 backgrounds and R1 campaign scenarios."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,sys
import pandas as pd
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from examples.revision_extended import run_pair
SCENARIOS=['no_campaign','accurate','underestimated','false_positive']
METRICS=['slo_pct','eval_pod_minutes','pre_slo_pct','event_slo_pct','post_slo_pct','eval_p95_latency_completed_s','eval_p99_latency_completed_s','ready_at_planned_onset']
def stats(x):
    n=len(x); m=x.mean();sd=x.std(ddof=1);hw=t.ppf(.975,n-1)*sd/np.sqrt(n)
    return dict(n=n,mean=m,sd=sd,low=m-hw,high=m+hw)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('month',type=int,choices=[10,11,12,1,2]);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args(); out=ROOT/'results'/f'rees_{2019 if a.month>=10 else 2020}_{a.month:02d}'
    df=pd.read_csv(out/'windows.csv')
    tasks=[]
    for day,z in df.groupby('day'):
        assert len(z)==110 and np.isclose(z.iloc[:60].rpm.mean(),360)
        for s in SCENARIOS:
            tasks.append((s,4000+100*a.month+int(day),.7,2,0,'rees',z.sort_values('minute').rpm.tolist(),{}))
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,group in enumerate(pool.map(run_pair,tasks),1):
            rows.extend(group)
            if i%10==0 or i==len(tasks):print(i,len(tasks),flush=True)
    d=pd.DataFrame(rows); d['day']=d.seed%100;d['month']=a.month;d['slo_pct']=100*d.eval_confirmed_slo_rate
    assert not d.duplicated(['day','scenario','policy']).any()
    assert d.groupby(['day','scenario']).eval_generated.nunique().max()==1
    assert (d.eval_generated==d.eval_completed_by_end+d.eval_outstanding_at_end).all()
    assert d[METRICS].notna().all().all()
    assert d.query("scenario=='no_campaign' and policy!='oracle_lookahead'").groupby('day')[METRICS].nunique().max().max()==1
    d.to_csv(out/'trials.csv',index=False)
    summaries=[];paired=[]
    for (s,policy),z in d.groupby(['scenario','policy']):
        for metric in METRICS:
            summaries.append(dict(scenario=s,policy=policy,metric=metric,**stats(z[metric])))
    for s,z in d.groupby('scenario'):
        for metric in METRICS:
            v=z.pivot(index='day',columns='policy',values=metric)
            for base in ['reactive','scheduled_hpa','oracle_lookahead']:
                paired.append(dict(scenario=s,comparator=base,metric=metric,**stats(v.beapas_verified-v[base])))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    print(d.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean().round(4))
if __name__=='__main__':main()
