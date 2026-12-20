"""Paired fixed-tick sweeps. Compile r5_queue.cpp first (see README)."""
import os,sys,ctypes as ct
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from examples.revision_pilot import oracle
from examples.revision_verification import Proportional
from src.core.simulator_repaired import generate_replay,NormalizedPredictive
from src.core.phase2c_policies import ArchetypePolicy
from src.event_aware.campaigns import generate,SCENARIOS
from src.event_aware.policy import EventAwarePolicy,PUBLIC_KEYS
from src.event_aware.verified_policy import VerifiedEventAwarePolicy
OUT=ROOT/'results/r5'
GRID=[(.9,1,0),(.7,2,0),(.5,2,0),(.7,3,0),(.7,2,1),(.5,2,1)]
POLICIES=['reactive','scheduled_hpa','beapas_verified','oracle_lookahead',
          'no_guardrail','history_linear','aapa_reconstructed','proportional']
kernel=ct.CDLL(str(ROOT/'examples/r5_queue.so')).replay
D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
kernel.argtypes=[ct.c_int,D,I,ct.c_int,D,I,I]
kernel.restype=None

def series(rows,events,util,policies,archive):
    """All base policies here ignore live replica count. Cooldown and clipping
    are applied once, inside the replay kernel. Features use past arrivals only."""
    pub=[{k:r[k] for k in PUBLIC_KEYS} for r in rows]
    factories={'reactive':lambda:EventAwarePolicy(pub,use_event=False,target_utilization=util),
       'scheduled_hpa':lambda:EventAwarePolicy(pub,target_utilization=util),
       'beapas_verified':lambda:VerifiedEventAwarePolicy(pub,target_utilization=util),
       'oracle_lookahead':lambda:oracle(rows,util),
       'no_guardrail':lambda:EventAwarePolicy(pub,use_guardrail=False,target_utilization=util),
       'history_linear':lambda:NormalizedPredictive(util),
       'aapa_reconstructed':lambda:ArchetypePolicy(ROOT/'models/phase2/lightgbm_model.txt',
           ROOT/'models/phase2/label_encoder.pkl',target_util=util),
       'proportional':lambda:Proportional(pub,target_utilization=util)}
    rates=[0.]+(np.histogram(events[:,0],np.arange(111)*60)[0]/60.).tolist()[:-1]
    for name in policies:
        base=factories[name]()
        demand=[]
        for m,rate in enumerate(rates):
            if name=='aapa_reconstructed':
                if m not in archive:
                    archive[m]=base.features_at(m*60,events[:,0].tolist())
                base.adapter._latest_features=archive[m]
            demand.append(base(rate,None,rates[:m+1],{'time':m*60}))
        yield name,np.asarray(demand,np.int32)

def measure(events,desired,minimum):
    finish=np.full(len(events),np.inf)
    allocated=np.empty(110,np.int32)
    ready=np.empty_like(allocated)
    kernel(len(events),events,desired,minimum,finish,allocated,ready)
    a=events[:,0]
    ix=np.searchsorted(a,[3600,4800,5400,6600])
    missed=(np.minimum(finish,6600)-a)>.5
    win=slice(ix[0],ix[-1])
    lat=(finish-a)[win][finish[win]<6600]
    p95,p99=np.percentile(lat,[95,99])
    result=dict(eval_generated=len(a[win]),eval_completed_by_end=len(lat),
        eval_confirmed_slo_violations=missed[win].sum(),slo_pct=100*missed[win].mean(),
        eval_pod_minutes=allocated[60:].sum(),eval_p95_latency_completed_s=p95,
        eval_p99_latency_completed_s=p99,ready_at_planned_onset=ready[80],
        floor_pct=100*(np.minimum(events[win,1],6600-a[win])>.5).mean())
    for prefix,i,j in zip(('pre','event','post'),ix,ix[1:]):
        result[prefix+'_slo_pct']=100*missed[i:j].mean()
    return result

def trial(task):
    sc,seed,grid,policies=task
    rows,_=generate(sc,seed)
    events=np.array(generate_replay([r['demand_rpm'] for r in rows],seed))
    archive,cache={},{}
    out=[]
    for u in sorted({g[0] for g in grid}):
        for name,targets in series(rows,events,u,policies,archive):
            for util,minimum,h in grid:
                if u!=util:continue
                desired=np.clip(targets+h,minimum,32)
                key=desired.tobytes()
                if key not in cache:cache[key]=measure(events,desired,minimum)
                out.append(dict(scenario=sc,seed=seed,policy=name,target=u,
                    min_replicas=minimum,headroom=h,**cache[key]))
    return out

def run(name,scenarios,seeds,grid,policies):
    OUT.mkdir(parents=True,exist_ok=True)
    tasks=[(s,k,grid,policies) for s in scenarios for k in seeds]
    out=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,batch in enumerate(pool.map(trial,tasks),1):
            out.extend(batch)
            if i%10==0:print(name,i,len(out),flush=True)
    df=pd.DataFrame(out)
    assert len(df)==len(tasks)*len(grid)*len(policies)
    df.to_csv(OUT/(name+'.csv'),index=False)
    return df

if __name__=='__main__':
    if sys.argv[1]=='grid':
        run('grid',SCENARIOS,range(100,110),GRID,POLICIES)
    elif sys.argv[1]=='calibrate':
        run('calibrate',['accurate'],range(100,110),
            [(u/100,m,h) for u in range(30,91) for m in (2,3) for h in (0,1)],
            POLICIES[:3])
    else: raise ValueError('Use grid or calibrate')
