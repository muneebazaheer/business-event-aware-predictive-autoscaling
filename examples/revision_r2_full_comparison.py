"""Complete fixed operating-point ablation, history and non-faithful AAPA comparisons."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,math
import pandas as pd
import simpy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from examples.phase3c_compare import EvaluationSimulator,evaluation_metrics
from examples.revision_pilot import CommonDownscale
from src.event_aware.campaigns import generate,SCENARIOS
from src.event_aware.policy import EventAwarePolicy,PUBLIC_KEYS
from src.core.simulator_repaired import generate_replay,NormalizedPredictive
from src.core.phase2c_policies import ArchetypePolicy
class Wrapper(CommonDownscale):
    def features_at(self,now,arrivals):
        if hasattr(self.base,'features_at'):return self.base.features_at(now,arrivals)
        return None
def run(task):
    scenario,seed=task; rows,_=generate(scenario,seed=seed)
    public=[{k:r[k] for k in PUBLIC_KEYS} for r in rows]
    rates=[r['demand_rpm'] for r in rows]; arrivals=generate_replay(rates,seed=seed)
    def lookahead(rps,replicas,history,ctx):
        now=ctx['time'];left=int(now//60);right=int((now+90-1e-9)//60)+1
        return max(1,math.ceil(max(rates[left:right] or [rates[-1]])/60*.1/.7-1e-12))
    factories={'no_guardrail':lambda:EventAwarePolicy(public,use_guardrail=False),'history_linear':lambda:NormalizedPredictive(),'aapa_reconstructed':lambda:ArchetypePolicy(ROOT/'models/phase2/lightgbm_model.txt',ROOT/'models/phase2/label_encoder.pkl'),'lookahead_startup':lambda:lookahead}
    out=[]
    lower=100*sum(d>.5 for a,d in arrivals if 3600<=a<6600)/sum(3600<=a<6600 for a,d in arrivals)
    for key,f in factories.items():
        sim=EvaluationSimulator(simpy.Environment(),Wrapper(f(),2),startup_seconds=30,scale_interval_seconds=60,slo_seconds=.5,min_replicas=2,max_replicas=32,eval_begin=3600,eval_end=6600)
        sim.run(arrivals,6600)
        assert {item[0] for item in sim.queue.items}=={i for i,r in sim.request_records.items() if r['status']=='queued'}
        m=evaluation_metrics(sim,3600,6600)
        rr=dict(scenario=scenario,seed=seed,policy=key,target=.7,min_replicas=2,slo_pct=100*m['eval_confirmed_slo_rate'],service_only_lower_bound_pct=lower,**m)
        for name,left,right in [('pre',3600,4800),('event',4800,5400),('post',5400,6600)]:
            q=[r for r in sim.request_records.values() if left<=r['arrival']<right]
            rr[name+'_slo_pct']=100*sum((r['completion']-r['arrival']>.5 if r['completion'] is not None else 6600-r['arrival']>.5) for r in q)/len(q)
        rr['ready_at_planned_onset']=next(x['ready_replicas'] for x in sim.metrics.timeline if x['time_s']==4800)
        out.append(rr)
    return out
if __name__=='__main__':
    p=ROOT/'results/r2_supplement';p.mkdir(exist_ok=True)
    out=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,rr in enumerate(pool.map(run,[(s,k) for s in SCENARIOS for k in range(100,110)]),1):
            out+=rr
            if i%10==0:print(i,flush=True)
    df=pd.concat([pd.read_csv(ROOT/'results/pilot_trials.csv'),pd.DataFrame(out)],ignore_index=True)
    assert not df.duplicated(['scenario','seed','policy']).any()
    pd.DataFrame(out).to_csv(p/'additional_baseline_trials.csv',index=False)
    df.to_csv(p/'full_fixed_trials.csv',index=False)
    fields=['slo_pct','eval_pod_minutes','eval_p95_latency_completed_s','eval_p99_latency_completed_s','ready_at_planned_onset','pre_slo_pct','event_slo_pct','post_slo_pct']
    df.groupby(['scenario','policy'])[fields].agg(['mean','std','count']).to_csv(p/'full_fixed_summary.csv')
    print(df.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean().to_string())
