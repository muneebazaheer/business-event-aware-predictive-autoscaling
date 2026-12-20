"""Fill every whole-minute lead through six minutes with the original SimPy code."""
from revision_r2_supplement import ROOT,run
import pandas as pd
if __name__=='__main__':
    old=pd.read_csv(ROOT/'results/r2_supplement/timing_full_trials.csv')
    tasks=[(f'timing_{s}_{i}_{l}',k,.7,2,0,'sensitivity',None,dict(startup=s,interval=i,lead=l))
           for s in (5,30,120,300) for i in (15,30,60) for l in (1,3,4,6) for k in range(100,110)]
    full=pd.concat([old,run(tasks,6)],ignore_index=True)
    assert len(full)==2520 and full.groupby(['startup','interval','lead','policy']).seed.nunique().eq(10).all()
    full.to_csv(ROOT/'results/r5/timing.csv',index=False)
    print(full.query("policy=='beapas_verified'").groupby(['startup','interval','lead']).slo_pct.mean().unstack())
