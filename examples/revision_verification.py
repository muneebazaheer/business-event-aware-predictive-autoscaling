"""Exploratory proportional verification and state transitions on delayed/partial surges."""
import sys, math, gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np,pandas as pd,simpy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from examples.revision_pilot import CommonDownscale
from examples.phase3c_compare import EvaluationSimulator,evaluation_metrics
from src.core.simulator_repaired import generate_replay
from src.event_aware.campaigns import generate,campaign_for,public_metadata
from src.event_aware.policy import PUBLIC_KEYS,EventAwarePolicy
from src.event_aware.verified_policy import VerifiedEventAwarePolicy
class Proportional(EventAwarePolicy):
    """After grace, use a two-observation mean uplift, capped by published uplift."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.baseline=None;self.state='not_applicable'
    def __call__(self,rps,replicas,history,context):
        desired=super().__call__(rps,replicas,history,context)
        now=context['time']/60;row=self.public.get(int(now),{})
        start=row.get('planned_start_minute'); self.state='not_applicable'
        if start is None or self.last_event_extra_rps<=0:return desired
        if now<start:
            self.baseline=min(history[-5:]);self.state='pre';return desired
        if self.baseline is None or now<start+2:
            self.state='grace';return desired
        uplift=max(0.,np.mean(history[-2:])-self.baseline)
        corrected=min(self.last_event_extra_rps,uplift)
        target=max(self.last_observed_floor,math.ceil((self.baseline+corrected)*self.service/self.target-1e-12))
        self.state='reduced' if corrected<self.last_event_extra_rps else 'confirmed'
        return target
def one(task):
    scenario,seed=task;rows,_=generate('accurate',seed)
    actual,delay={'false_positive':(0,0),'partial':(500,0),'delayed_partial':(500,4),'delayed_accurate':(1200,4)}[scenario]
    campaign=replace(campaign_for('accurate'),actual_extra_rpm=actual,actual_start_minute=80+delay)
    for i,row in enumerate(rows):
        extra=actual if 80+delay<=i<90+delay else 0
        row.update(public_metadata(campaign,i),demand_rpm=row['baseline_rpm']+extra)
    public=[{k:r[k] for k in PUBLIC_KEYS} for r in rows]
    replay=generate_replay([r['demand_rpm'] for r in rows],seed)
    data=[];logs=[]
    for name,C in [('scheduled_hpa',EventAwarePolicy),('beapas_verified',VerifiedEventAwarePolicy),('proportional',Proportional)]:
        base=C(public);common=CommonDownscale(base,2)
        def policy(rps,replicas,history,context):
            target=common(rps,replicas,history,context)
            state=getattr(base,'last_verification',getattr(base,'state','scheduled'))
            logs.append(dict(scenario=scenario,seed=seed,policy=name,time=context['time'],rps=rps,replicas=replicas,target=target,state=state))
            return target
        sim=EvaluationSimulator(simpy.Environment(),policy,startup_seconds=30,scale_interval_seconds=60,slo_seconds=.5,min_replicas=2,max_replicas=32,eval_begin=3600,eval_end=6600)
        sim.run(replay,6600)
        assert {x[0] for x in sim.queue.items}=={i for i,r in sim.request_records.items() if r['status']=='queued'}
        assert sum(x['status']=='running' for x in sim.request_records.values())==sum(p.busy for p in sim.pods)
        data.append(dict(scenario=scenario,seed=seed,policy=name,**evaluation_metrics(sim,3600,6600)))
        del sim;gc.collect()
    return data,logs
def main():
    inputs=[(s,i) for s in ['false_positive','partial','delayed_partial','delayed_accurate'] for i in range(100,110)]
    data=[];logs=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for d,l in pool.map(one,inputs):data.extend(d);logs.extend(l)
    out=ROOT/'results'/'r1_verification';out.mkdir(exist_ok=True)
    df=pd.DataFrame(data);df['slo_pct']=df.eval_confirmed_slo_rate*100
    df.to_csv(out/'trials.csv',index=False);pd.DataFrame(logs).to_csv(out/'timeline.csv',index=False)
    print(df.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean().round(3).to_string())
if __name__=='__main__':main()
