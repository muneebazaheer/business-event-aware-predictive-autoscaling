"""Complete the timing factorial and test independently selected average-budget settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from examples.revision_extended import run_pair

def run(tasks,workers):
    data=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(run_pair,tasks),1):
            data.extend(rows)
            if i%20==0 or i==len(tasks):print(f'{i}/{len(tasks)}',flush=True)
    d=pd.DataFrame(data);d['slo_pct']=100*d.eval_confirmed_slo_rate
    return d

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['timing','budget']);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    out=ROOT/'results/r2_supplement';out.mkdir(exist_ok=True)
    if a.kind=='timing':
        old=pd.read_csv(ROOT/'results/sensitivity_trials.csv')
        old=old[old.scenario.str.startswith('timing_')].copy()
        done=set(old.scenario)
        tasks=[]
        for startup in [5,30,120,300]:
            for interval in [15,30,60]:
                for lead in [0,2,5]:
                    name=f'timing_{startup}_{interval}_{lead}'
                    if name not in done:
                        for seed in range(100,110):
                            tasks.append((name,seed,.7,2,0,'sensitivity',None,dict(startup=startup,interval=interval,lead=lead)))
        new=run(tasks,a.workers)
        df=pd.concat([old,new],ignore_index=True)
        assert len(df)==1080 and not df.duplicated(['scenario','seed','policy']).any()
        df.to_csv(out/'timing_full_trials.csv',index=False)
        df.groupby(['startup','interval','lead','policy'])[['slo_pct','eval_pod_minutes']].agg(['mean','std']).to_csv(out/'timing_full_summary.csv')
    else:
        # Select on R1 fixed sweep only, then evaluate new seeds. Pool three scenario types with equal weights.
        old=pd.read_csv(ROOT/'results/pareto_trials.csv')
        scenarios=['accurate','false_positive','no_campaign']
        old=old[old.scenario.isin(scenarios)&old.policy.isin(['reactive','scheduled_hpa','beapas_verified'])]
        g=old.groupby(['policy','target','min_replicas','headroom'])[['slo_pct','eval_pod_minutes']].mean().reset_index()
        # Ex-ante expected expenditure limits, not exact per-run cost caps. No evaluation outcomes used in selection.
        chosen=[]
        for budget in [125,150]:
            for policy,z in g.groupby('policy'):
                eligible=z[z.eval_pod_minutes<=budget]
                if len(eligible):
                    row=eligible.sort_values(['slo_pct','eval_pod_minutes']).iloc[0].to_dict();row['budget']=budget;chosen.append(row)
        c=pd.DataFrame(chosen);c.to_csv(out/'budget_selection.csv',index=False);print(c,flush=True)
        cfgs=c[['target','min_replicas','headroom']].drop_duplicates().itertuples(index=False,name=None)
        tasks=[(s,seed,u,int(m),int(h),'pareto',None,{}) for u,m,h in cfgs for s in scenarios for seed in range(300,310)]
        raw=run(tasks,a.workers)
        raw.to_csv(out/'budget_raw_trials.csv',index=False)
        results=raw.merge(c[['policy','target','min_replicas','headroom','budget']],on=['policy','target','min_replicas','headroom'])
        results.to_csv(out/'budget_test_trials.csv',index=False)
        print(results.groupby(['budget','policy'])[['slo_pct','eval_pod_minutes']].mean().to_string())
if __name__=='__main__':main()
