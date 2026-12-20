"""Per-condition uncertainty including the extended timing study. Units match CSV fields."""
from r5_report import O,R,stats,V,C,FIELDS
import pandas as pd
def main():
    data=[];pairs=[]
    for name,path in [('holdout',O/'holdout.csv'),('timing',O/'timing.csv'),
                      ('sensitivity',R/'sensitivity_trials.csv'),('verification',R/'verification_trials.csv'),
                      ('trace',R/'trace_trials.csv'),('retail',R/'r2_retail/retail_test_trials.csv'),
                      ('matched',O/'direct.csv')]:
        d=pd.read_csv(path)
        if name=='sensitivity':d=d[~d.scenario.str.startswith('timing_')]
        if name=='matched':d=d[d.scenario=='accurate']
        fields=['scenario']+(['target','min_replicas','headroom'] if name=='holdout' else [])
        for keys,g in d.groupby(fields):
            cond=dict(study=name,**dict(zip(fields,keys)))
            for policy,z in g.groupby('policy'):
                assert z.seed.nunique()==len(z) and len(z)>=10
                for f in FIELDS:
                    if f in z and z[f].notna().all():
                        data.append(dict(**cond,policy=policy,metric=f,**stats(z[f])))
            for f in (V,C):
                a=g.pivot(index='seed',columns='policy',values=f)
                assert not a.isna().any().any()
                ref='verified_default' if name=='retail' else 'beapas_verified'
                for comp in a:
                    if comp!=ref:
                        pairs.append(dict(**cond,policy=ref,comparator=comp,metric=f,**stats(a[ref]-a[comp])))
    pd.DataFrame(data).to_csv(O/'condition_intervals.csv',index=False)
    pd.DataFrame(pairs).to_csv(O/'condition_paired.csv',index=False)
if __name__=='__main__':main()
