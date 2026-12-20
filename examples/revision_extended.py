"""R1 pilot: common cooldown/replica limits, 10 paired seeds, no oracle leakage.
Fixed simulator request accounting; exploratory synthetic results only.
Run: python examples/revision_pilot.py --workers 5
"""
import argparse
import gc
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
    scenario, seed, util, minimum, headroom, kind, trace, params = task
    rows, _ = generate(scenario if scenario in SCENARIOS else 'accurate', seed=seed)
    if trace is not None:
        for row, bg in zip(rows, trace):
            row['demand_rpm'] = float(bg) + row['true_event_extra_rpm']
    if params:
        # Structured synthetic perturbations: event plan and realised demand are separate.
        from dataclasses import replace
        from src.event_aware.campaigns import campaign_for, public_metadata
        cfg = campaign_for('accurate')
        planned = params.get('planned',1200)
        actual = params.get('actual',1200)
        delay = params.get('delay',0)
        duration = params.get('duration',10)
        lead = params.get('lead',15)
        cfg = replace(cfg, announced_minute=80-lead, planned_extra_rpm=planned,
                      planned_duration_minutes=duration, actual_extra_rpm=actual,
                      actual_start_minute=80+delay, actual_duration_minutes=duration)
        for i,row in enumerate(rows):
            base = row['baseline_rpm']
            phase = i-(80+delay)
            extra = actual if 0<=phase<duration else 0
            if params.get('shape')=='ramp' and extra:
                extra *= min(1,(phase+1)/max(1,duration//2))
            if params.get('shape')=='double' and extra and duration//3<=phase<2*duration//3:
                extra *= .25
            row.update(public_metadata(cfg,i),true_event_extra_rpm=extra,demand_rpm=base+extra)
    startup=params.get('startup',30)
    interval=params.get('interval',60)
    
    public = [{k: x[k] for k in PUBLIC_KEYS} for x in rows]
    replay = generate_replay([x['demand_rpm'] for x in rows],seed=seed)
    end = len(rows)*60
    kwargs = dict(target_utilization=util,startup_seconds=startup,decision_interval_seconds=interval)
    factories = {
        'reactive': lambda: EventAwarePolicy(public, use_event=False, **kwargs),
        'scheduled_hpa': lambda: EventAwarePolicy(public, **kwargs),
        'beapas_verified': lambda: VerifiedEventAwarePolicy(public, verification_delay_minutes=params.get('grace',2), min_realized_fraction=params.get('threshold',.25), **kwargs),
        'oracle_lookahead': lambda: oracle(rows, util),
    }
    if kind=='sensitivity':
        factories.pop('oracle_lookahead')
        if scenario=='error_-0.5':
            factories['no_guardrail'] = lambda: EventAwarePolicy(public,use_guardrail=False,**kwargs)
        if scenario.startswith('verify_'):
            factories.pop('reactive')
    result = []
    for variant, factory in factories.items():
        base = factory()
        def adjusted(rps, replicas, history, context):
            return base(rps,replicas,history,context)+headroom
        policy = CommonDownscale(adjusted, minimum)
        sim = EvaluationSimulator(simpy.Environment(),policy,
              startup_seconds=startup,scale_interval_seconds=interval,slo_seconds=.5,
              min_replicas=minimum,max_replicas=32,eval_begin=3600,eval_end=end)
        sim.run(replay,end)
        queued = {item[0] for item in sim.queue.items}
        assert queued == {i for i,r in sim.request_records.items() if r['status']=='queued'}
        assert sum(r['status']=='running' for r in sim.request_records.values()) == sum(p.busy for p in sim.pods)
        metrics = evaluation_metrics(sim,3600,end)
        r = dict(scenario=scenario,seed=seed,policy=variant,target=util,min_replicas=minimum,headroom=headroom,kind=kind,**params,**metrics)
        for name, left, right in [('pre',3600,4800),('event',4800,5400),('post',5400,end)]:
            arrivals = [x for x in sim.request_records.values() if left<=x['arrival']<right]
            violations = sum((x['completion']-x['arrival']>.5 if x['completion'] is not None else end-x['arrival']>.5) for x in arrivals)
            r[name+'_n'] = len(arrivals)
            r[name+'_violations'] = violations
            r[name+'_slo_pct'] = violations*100/len(arrivals) if arrivals else np.nan
        r['ready_at_planned_onset'] = next(x['ready_replicas'] for x in sim.metrics.timeline if x['time_s']==4800)
        result.append(r)
        del sim, metrics, policy
        gc.collect()
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--kind',choices=['pareto','trace','sensitivity'],required=True)
    p.add_argument('--trace-file',type=Path)
    a=p.parse_args()
    seeds=range(100,110)
    tasks=[]
    if a.kind=='pareto':
        # Fixed sweep configurations, not fitted on test outcomes.
        for scenario in SCENARIOS:
            for u,m,h in [(.9,1,0),(.7,2,0),(.5,2,0),(.7,3,0),(.7,2,1),(.5,2,1)]:
                for seed in seeds: tasks.append((scenario,seed,u,m,h,'pareto',None,{}))
    elif a.kind=='trace':
        traces=pd.read_csv(a.trace_file)
        for seed,g in traces.groupby('seed'):
            for scenario in ('accurate','false_positive','underestimated','no_campaign'):
                tasks.append((scenario,int(seed),.7,2,0,'trace',g.sort_values('minute').rpm.tolist(),{}))
    else:
        configs = []
        for error in [-1,-.5,0,.5,1,2]:
            configs.append((f'error_{error}',dict(planned=1200*(1+error))))
        for shape in ['ramp','double']:
            for duration in [5,20]: configs.append((f'{shape}_{duration}',dict(shape=shape,duration=duration)))
        for s,i in [(5,15),(30,60),(120,30),(300,60)]:
            for lead in [0,2,5]:
                configs.append((f'timing_{s}_{i}_{lead}',dict(startup=s,interval=i,lead=lead)))
        for delay,threshold,grace in [(0,.25,2),(4,.25,2),(8,.25,2),(4,.5,2),(4,.75,2),(4,.25,1),(4,.25,5)]:
            configs.append((f'verify_{delay}_{threshold}_{grace}',dict(actual=500,delay=delay,threshold=threshold,grace=grace)))
        for scenario,params in configs:
            for seed in seeds: tasks.append((scenario,seed,.7,2,0,'sensitivity',None,params))
    output=ROOT/'results'/('r1_'+a.kind)
    output.mkdir(parents=True,exist_ok=True)
    if a.kind=='pareto':
        existing=output/'trials.jsonl'
        completed=set()
        if existing.exists():
            old=pd.read_json(existing,lines=True,precise_float=True)
            completed=set(tuple(x) for x in old[['scenario','seed','target','min_replicas','headroom']].drop_duplicates().itertuples(index=False,name=None))
        tasks=[x for x in tasks if tuple(x[:5]) not in completed]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for k, rows in enumerate(pool.map(run_pair,tasks),1):
            df=pd.DataFrame(rows)
            df['slo_pct']=df.eval_confirmed_slo_rate*100
            # JSONL accommodates differing parameters without CSV schema issues.
            with (output/'trials.jsonl').open('a' if k>1 or (a.kind=='pareto' and completed) else 'w') as f:
                f.write(df.to_json(orient='records',lines=True)+'\n')
            if k%20==0 or k==len(tasks):print(f'{a.kind}: {k}/{len(tasks)}',flush=True)
    df=pd.read_json(output/'trials.jsonl',lines=True,precise_float=True).drop_duplicates(['scenario','seed','policy','target','min_replicas','headroom'])
    df.to_csv(output/'trials.csv',index=False)
    group=['scenario','policy','target','min_replicas','headroom']
    stats=df.groupby(group)[['slo_pct','eval_pod_minutes','pre_slo_pct','event_slo_pct','post_slo_pct','eval_p95_latency_completed_s','eval_p99_latency_completed_s']].agg(['mean','std','count'])
    stats.columns=['_'.join(x) for x in stats.columns]
    stats.to_csv(output/'summary.csv')
if __name__=='__main__': main()
