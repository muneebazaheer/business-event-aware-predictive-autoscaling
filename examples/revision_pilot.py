"""R1 pilot: common cooldown/replica limits, 10 paired seeds, no oracle leakage.
Fixed simulator request accounting; exploratory synthetic results only.
Run: python examples/revision_pilot.py --workers 5
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import simpy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.phase3c_compare import EvaluationSimulator, evaluation_metrics
from src.core.simulator_repaired import generate_replay, NormalizedHPA
from src.event_aware.campaigns import generate, SCENARIOS
from src.event_aware.policy import EventAwarePolicy, PUBLIC_KEYS
from src.event_aware.verified_policy import VerifiedEventAwarePolicy

class CommonDownscale:
    """Same 300 s between downscale requests as the original HPA."""
    def __init__(self, base, minimum=2):
        self.base, self.minimum, self.last_down = base, minimum, -float('inf')
    def __call__(self, rps, replicas, history, context):
        desired = max(self.minimum, self.base(rps, replicas, history, context))
        if desired < replicas:
            if context['time'] - self.last_down < 300:
                return replicas
            self.last_down = context['time']
        return desired

def oracle(rows, target):
    """Privileged comparator: maximum true minute rate in current/next minute.
    Not a proven global optimum; uses forecast unavailable to deployable policies."""
    def policy(rps, replicas, history, context):
        minute = int(context['time']//60)
        peak = max(r['demand_rpm'] for r in rows[minute:minute+2])/60
        return max(1, math.ceil(peak*.1/target-1e-12))
    return policy

def run_pair(task):
    scenario, seed, util, minimum = task
    rows, _ = generate(scenario, seed=seed)
    public = [{k: x[k] for k in PUBLIC_KEYS} for x in rows]
    replay = generate_replay([x['demand_rpm'] for x in rows],seed=seed)
    end = len(rows)*60
    kwargs = dict(target_utilization=util)
    factories = {
        'reactive': lambda: EventAwarePolicy(public, use_event=False, **kwargs),
        'scheduled_hpa': lambda: EventAwarePolicy(public, **kwargs),
        'beapas_verified': lambda: VerifiedEventAwarePolicy(public, **kwargs),
        'oracle_lookahead': lambda: oracle(rows, util),
    }
    result = []
    for variant, factory in factories.items():
        policy = CommonDownscale(factory(), minimum)
        sim = EvaluationSimulator(simpy.Environment(),policy,
              startup_seconds=30,scale_interval_seconds=60,slo_seconds=.5,
              min_replicas=minimum,max_replicas=32,eval_begin=3600,eval_end=end)
        sim.run(replay,end)
        queued = {item[0] for item in sim.queue.items}
        assert queued == {i for i,r in sim.request_records.items() if r['status']=='queued'}
        assert sum(r['status']=='running' for r in sim.request_records.values()) == sum(p.busy for p in sim.pods)
        metrics = evaluation_metrics(sim,3600,end)
        r = dict(scenario=scenario,seed=seed,policy=variant,target=util,min_replicas=minimum,**metrics)
        for name, left, right in [('pre',3600,4800),('event',4800,5400),('post',5400,end)]:
            arrivals = [x for x in sim.request_records.values() if left<=x['arrival']<right]
            violations = sum((x['completion']-x['arrival']>.5 if x['completion'] is not None else end-x['arrival']>.5) for x in arrivals)
            r[name+'_n'] = len(arrivals)
            r[name+'_violations'] = violations
            r[name+'_slo_pct'] = violations*100/len(arrivals) if arrivals else np.nan
        r['ready_at_planned_onset'] = next(x['ready_replicas'] for x in sim.metrics.timeline if x['time_s']==4800)
        result.append(r)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--first-seed',type=int,default=100)
    p.add_argument('--scenario',choices=['all',*SCENARIOS],default='all')
    p.add_argument('--target',type=float,default=.7)
    p.add_argument('--min-replicas',type=int,default=2)
    a=p.parse_args()
    scenarios=SCENARIOS if a.scenario=='all' else (a.scenario,)
    tasks=[(s,i,a.target,a.min_replicas) for s in scenarios for i in range(a.first_seed,a.first_seed+a.seeds)]
    out=ROOT/'results'/'revision_pilot'
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for k, result in enumerate(pool.map(run_pair,tasks),1):
            records.extend(result)
            if k%10==0 or k==len(tasks):
                print(f'{k}/{len(tasks)} paired workloads complete',flush=True)
    df=pd.DataFrame(records)
    df['slo_pct']=df.eval_confirmed_slo_rate*100
    df.to_csv(out/'trials.csv',index=False)
    fields=['slo_pct','eval_pod_minutes','eval_p95_latency_completed_s','eval_p99_latency_completed_s','pre_slo_pct','event_slo_pct','post_slo_pct','ready_at_planned_onset']
    def stats(series):
        n=len(series); m=series.mean(); sd=series.std(ddof=1)
        hw=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
        return [n,m,sd,m-hw,m+hw]
    summary=[]
    for (s,p),g in df.groupby(['scenario','policy']):
        for f in fields:
            summary.append([s,p,f,*stats(g[f])])
    pd.DataFrame(summary,columns=['scenario','policy','metric','n','mean','sd','ci95_low','ci95_high']).to_csv(out/'summary.csv',index=False)
    pairs=[]
    for s,g in df.groupby('scenario'):
        v=g.pivot(index='seed',columns='policy',values=['slo_pct','eval_pod_minutes'])
        for base in ['reactive','scheduled_hpa','oracle_lookahead']:
            for f in ['slo_pct','eval_pod_minutes']:
                pairs.append([s,base,f,*stats(v[f]['beapas_verified']-v[f][base])])
    pd.DataFrame(pairs,columns=['scenario','comparator','metric','n','mean_difference','sd','ci95_low','ci95_high']).to_csv(out/'paired.csv',index=False)
    print(df.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean().round(3).to_string())
if __name__=='__main__': main()
