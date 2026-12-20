"""Regression tests for matched resources, hindsight envelopes and cross-engine parity."""
from pathlib import Path
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parents[1]/'results/r5'

def test_all_costs_matched_without_dropping_seeds():
    d=pd.read_csv(O/'direct.csv')
    x=d[d.policy!='peak_oracle']
    assert set(x.seed)==set(range(8100,8120))
    assert x.groupby('seed').policy.nunique().eq(3).all()
    assert len(x)==60 and x.eval_pod_minutes.eq(210).all()
    p=x.pivot(index='seed',columns='policy',values='slo_pct')
    assert np.array_equal(p.beapas_verified,p.scheduled_hpa)
    assert np.isclose((p.beapas_verified-p.reactive).mean(),-.8877885660538828)

def test_true_service_floor():
    x=pd.read_csv(O/'direct.csv').query("policy=='peak_oracle'")
    assert len(x)==140 and (x.slo_pct-x.floor_pct).abs().max()<1e-10
    grid=pd.read_csv(O/'holdout.csv')
    assert (grid.slo_pct+1e-10>=grid.floor_pct).all()

def test_grid_oracle_feasibility_and_optimum():
    best=pd.read_csv(O/'hindsight.csv')
    d=pd.read_csv(O/'holdout.csv')
    assert len(best)==280 and (best.eval_pod_minutes<=best.cap).all()
    assert len(d)==8960 and d.groupby(['scenario','seed']).size().eq(64).all()
    for (s,k),g in d.groupby(['scenario','seed']):
        for r in best[(best.scenario==s)&(best.seed==k)].itertuples():
            feasible=g[g.eval_pod_minutes<=r.cap]
            assert abs(feasible.slo_pct.min()-r.slo_pct)<1e-10

def test_replay_parity():
    d=pd.read_csv(O/'parity.csv')
    assert len(d)==33 and set(d.n)=={60,490,1680}
    assert d.max_abs_diff.max()<1e-7

def test_timing_grid():
    d=pd.read_csv(O/'timing.csv')
    assert len(d)==2520 and set(d.lead)==set(range(7))
    assert d.groupby(['startup','interval','lead','policy']).seed.nunique().eq(10).all()
    z=d.query("policy=='beapas_verified'").groupby(['startup','interval','lead']).slo_pct.mean().unstack()
    assert (z.loc[(300,60)]>1).all()
    assert (z.loc[(30,60)][1]<1) and (z.loc[(120,60)][1]>1)

def test_calibration_common_cost():
    d=pd.read_csv(O/'calibrate.csv')
    c=d.groupby(['policy','target','min_replicas','headroom']).eval_pod_minutes.agg(['min','max'])
    c=c[c['min']==c['max']].reset_index()
    assert set.intersection(*(set(z['min']) for _,z in c.groupby('policy')))=={210}
