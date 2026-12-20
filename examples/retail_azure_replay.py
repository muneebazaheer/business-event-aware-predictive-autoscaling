"""Cross-domain sensitivity replay: empirical retail ratios applied to Azure backgrounds.
No actual event timestamps or HTTP conversion inferred. All event timing is synthetic."""
import argparse, math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import simpy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from examples.phase3c_compare import EvaluationSimulator,evaluation_metrics
from examples.revision_pilot import CommonDownscale
from src.core.simulator_repaired import generate_replay
from src.event_aware.campaigns import campaign_for,public_metadata
from src.event_aware.policy import EventAwarePolicy,PUBLIC_KEYS
from src.event_aware.verified_policy import VerifiedEventAwarePolicy

def replay_task(task):
    row,background,scenario,configs=task
    split=row['split']; seed=int(row['azure_seed'])+(1000 if split=='validation' else 2000)
    predicted=360*max(0,row['predicted_ratio']-1)
    actual=360*(row['actual_ratio']-1)
    delay=4 if scenario=='delayed' else 0
    if scenario=='cancelled': actual=0
    cfg=replace(campaign_for('accurate'),event_type='retail_proxy',planned_extra_rpm=predicted,actual_extra_rpm=actual,actual_start_minute=80+delay)
    public=[dict(minute=i,**public_metadata(cfg,i)) for i in range(110)]
    rates=[max(0,float(b)+(actual if 80+delay<=i<90+delay else 0)) for i,b in enumerate(background)]
    common=generate_replay(rates,seed=seed)
    out=[]
    for name,threshold,grace,util,minimum,headroom in configs:
        kwargs=dict(target_utilization=util)
        if name.startswith('reactive'): base=EventAwarePolicy(public,use_event=False,**kwargs)
        elif name.startswith('scheduled'): base=EventAwarePolicy(public,**kwargs)
        elif name=='lookahead':
            def base(rps,replicas,history,ctx):
                # Perfect expected arrival rate across startup + next decision interval.
                now=ctx['time']; left=int(now//60); right=int((now+30+60-1e-9)//60)+1
                peak=max(rates[left:right] or [rates[-1]])/60
                return max(1,math.ceil(peak*.1/util-1e-12))
        else: base=VerifiedEventAwarePolicy(public,min_realized_fraction=threshold,verification_delay_minutes=grace,**kwargs)
        def adjusted(rps,replicas,history,ctx):return base(rps,replicas,history,ctx)+headroom
        sim=EvaluationSimulator(simpy.Environment(),CommonDownscale(adjusted,minimum),startup_seconds=30,scale_interval_seconds=60,slo_seconds=.5,min_replicas=minimum,max_replicas=32,eval_begin=3600,eval_end=6600)
        sim.run(common,6600)
        assert {item[0] for item in sim.queue.items}=={i for i,r in sim.request_records.items() if r['status']=='queued'}
        m=evaluation_metrics(sim,3600,6600)
        out.append(dict(split=split,store_id=row['store_id'],dt=row['dt'],seed=seed,azure_seed=row['azure_seed'],scenario=scenario,policy=name,threshold=threshold,grace=grace,target=util,min_replicas=minimum,headroom=headroom,predicted_rpm=predicted,actual_rpm=actual,slo_pct=100*m['eval_confirmed_slo_rate'],**m))
    return out

def run(tasks,workers):
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rec in enumerate(pool.map(replay_task,tasks),1):
            rows.extend(rec)
            if i%5==0 or i==len(tasks):print(f'{i}/{len(tasks)} paired blocks',flush=True)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--results',type=Path,default=ROOT/'results/r2_retail');a=p.parse_args()
    selected=pd.read_csv(a.results/'retail_selected.csv'); traces=pd.read_csv(ROOT/'results/azure_windows.csv')
    arrays={int(seed):g.sort_values('minute').rpm.tolist() for seed,g in traces.groupby('seed')}
    def background(r):
        # validation uses independent synthetic background; evaluation uses saved distinct Azure windows
        if r['split']=='validation':return np.clip(360+np.random.default_rng(int(r['azure_seed'])+3000).normal(0,12,110),1,None).tolist()
        return arrays[int(r['azure_seed'])]
    val=selected[selected.split=='validation'].to_dict('records')
    test=selected[selected.split=='evaluation'].to_dict('records')
    base=[('reactive',0,0,.7,2,0),('scheduled',0,0,.7,2,0),('verified_default',.25,2,.7,2,0)]
    tuning=[('v_0.25_1',.25,1,.7,2,0),('v_0.25_5',.25,5,.7,2,0),('v_0.5_2',.5,2,.7,2,0)]
    # Selection criterion stated before test: average of scenarios, cost minimum subject to +0.25 pp mean SLO.
    vv=run([(r,background(r),s,base+tuning) for r in val for s in ['observed','cancelled','delayed']],a.workers)
    vv.to_csv(a.results/'retail_validation_trials.csv',index=False)
    avg=vv.groupby('policy')[['slo_pct','eval_pod_minutes']].mean()
    avg['eligible']=avg.slo_pct<=avg.loc['scheduled','slo_pct']+.25
    candidates=avg[avg.index.str.startswith(('verified','v_')) & avg.eligible]
    chosen=candidates.sort_values(['eval_pod_minutes','slo_pct']).index[0] if len(candidates) else 'scheduled'
    avg['selected']=avg.index==chosen;avg.to_csv(a.results/'retail_tuning.csv')
    configs=base+[('lookahead',0,0,.7,2,0)]
    if chosen not in ['scheduled','verified_default']:
        q=next(c for c in tuning if c[0]==chosen);configs.append(('verified_tuned',*q[1:]))
    print('Selected',chosen,flush=True)
    ev=run([(r,background(r),s,configs) for r in test for s in ['observed','cancelled','delayed']],a.workers)
    ev.to_csv(a.results/'retail_test_trials.csv',index=False)
    print(ev.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean().to_string())
    paired=[]
    for s,g in ev.groupby('scenario'):
        for name in [x for x in g.policy.unique() if x.startswith('verified')]:
            for comparator in ['reactive','scheduled','lookahead']:
                for field in ['slo_pct','eval_pod_minutes']:
                    v=g.pivot(index='seed',columns='policy',values=field);d=v[name]-v[comparator];hw=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                    paired.append(dict(scenario=s,policy=name,comparator=comparator,metric=field,n=len(d),mean_difference=d.mean(),ci95_low=d.mean()-hw,ci95_high=d.mean()+hw))
    pd.DataFrame(paired).to_csv(a.results/'retail_paired.csv',index=False)
if __name__=='__main__':main()
