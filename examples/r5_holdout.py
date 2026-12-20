"""Fresh paired runs, resource-aware hindsight selection and a true service bound."""
from r5_sweep import *
from examples.phase3c_compare import EvaluationSimulator,evaluation_metrics
from examples.revision_pilot import CommonDownscale
import simpy
SEEDS=range(8100,8120)
EXTRA=[(.31,3,0),(.40,2,0)]
MATCH=dict(reactive=EXTRA[0],scheduled_hpa=EXTRA[1],beapas_verified=EXTRA[1])

def peak_plan(events):
    # Each arrival starts service immediately in the ideal infinite-server system.
    # Peak occupancy occurs at an arrival (or is carried into the interval).
    times=events[:,0]
    ends=np.sort(events.sum(axis=1))
    occ=np.arange(1,len(times)+1)-np.searchsorted(ends,times,side='right')
    plan=[]
    for t in range(0,6600,60):
        i,j=np.searchsorted(times,[t,t+90])
        carry=i-np.searchsorted(ends,t,side='right')
        plan.append(max(2,carry,int(occ[i:j].max(initial=0))))
    assert max(plan)<=32
    return np.array(plan,np.int32)

def direct(task):
    sc,seed=task
    rows,_=generate(sc,seed)
    pub=[{k:r[k] for k in PUBLIC_KEYS} for r in rows]
    replay=generate_replay([r['demand_rpm'] for r in rows],seed)
    events=np.asarray(replay)
    plan=peak_plan(events)
    cfg={'peak_oracle':(None,2,0)}
    if sc=='accurate':cfg.update(MATCH)
    out=[]
    for name,(u,minimum,h) in cfg.items():
        if name=='peak_oracle':
            def base(rate,n,history,ctx):return int(plan[int(ctx['time']//60)])
        elif name=='beapas_verified':base=VerifiedEventAwarePolicy(pub,target_utilization=u)
        else:base=EventAwarePolicy(pub,use_event=name=='scheduled_hpa',target_utilization=u)
        sim=EvaluationSimulator(simpy.Environment(),CommonDownscale(base,minimum),
            startup_seconds=30,scale_interval_seconds=60,slo_seconds=.5,
            min_replicas=minimum,max_replicas=32,eval_begin=3600,eval_end=6600)
        sim.run(replay,6600)
        assert {x[0] for x in sim.queue.items}=={i for i,r in sim.request_records.items() if r['status']=='queued'}
        m=evaluation_metrics(sim,3600,6600)
        ev=events[events[:,0]>=3600]
        floor=int((np.minimum(6600-ev[:,0],ev[:,1])>.5).sum())
        assert m['eval_confirmed_slo_violations']>=floor
        if name=='peak_oracle':
            assert m['eval_confirmed_slo_violations']==floor
        for prefix,left,right in [('pre',3600,4800),('event',4800,5400),('post',5400,6600)]:
            block=[r for r in sim.request_records.values() if left<=r['arrival']<right]
            m[prefix+'_slo_pct']=100*sum((r['completion'] or 6600)-r['arrival']>.5 for r in block)/len(block)
        m['ready_at_planned_onset']=sim.metrics.timeline[80]['ready_replicas']
        out.append(dict(scenario=sc,seed=seed,policy=name,target=u,min_replicas=minimum,
            headroom=h,floor_pct=100*floor/len(ev),slo_pct=100*m['eval_confirmed_slo_rate'],**m))
    return out

if __name__=='__main__':
    if sys.argv[1]=='direct':
        tasks=[(s,k) for s in SCENARIOS for k in SEEDS]
        out=[]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i,batch in enumerate(pool.map(direct,tasks),1):
                out.extend(batch)
                if i%10==0:print(i,len(out),flush=True)
        pd.DataFrame(out).to_csv(OUT/'direct.csv',index=False)
    elif sys.argv[1]=='grid':
        run('holdout',SCENARIOS,SEEDS,GRID+EXTRA,POLICIES)
    else:raise ValueError('Choose direct or grid')
