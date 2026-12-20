"""Generate the manuscript table from paired daily replays and verify matched controls."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import json
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('paper',type=Path)
    args=p.parse_args()
    labels={'no_campaign':'No injection','accurate':'Accurate','underestimated':'Underestimated','false_positive':'False positive'}
    policies=['reactive','scheduled_hpa','beapas_verified','oracle_lookahead']
    lines=[];summary=[]
    for m,month,n in [(10,'October',31),(11,'November',30),(12,'December',31),(1,'January',31),(2,'February',29)]:
        out=ROOT/'results'/f'rees_{2019 if m>=10 else 2020}_{m:02d}'
        if not (out/'trials.csv').exists():continue
        d=pd.read_csv(out/'trials.csv')
        assert len(d)==n*16
        assert not d.duplicated(['day','scenario','policy']).any()
        assert np.all(d.groupby(['day','scenario']).eval_generated.nunique()==1)
        assert d.seed.nunique()==n
        windows=pd.read_csv(out/'windows.csv')
        assert len(windows)==110*n
        print(month, 'empty window minutes',int((windows.events==0).sum()))
        print(json.loads((out/'audit.json').read_text()))
        z=d.groupby(['scenario','policy'])[['slo_pct','eval_pod_minutes']].mean()
        for key,name in labels.items():
            vals=[f"{z.loc[(key,policy),'slo_pct']:.2f} / {z.loc[(key,policy),'eval_pod_minutes']:.1f}" for policy in policies]
            lines.append(' & '.join([month,name]+vals)+r'\\')
        if m!=2:lines.append(r'\midrule')
        costs=d.pivot(index='day',columns=['scenario','policy'],values='eval_pod_minutes')
        sched=costs['false_positive','scheduled_hpa']
        ver=costs['false_positive','beapas_verified']
        ctrl=costs['no_campaign','reactive']
        assert np.allclose(costs['false_positive','reactive'],ctrl)
        daily=pd.DataFrame({'scheduled':sched,'verified':ver,'unannounced_background':ctrl,'avoided':sched-ver})
        daily.to_csv(out/'excess_cost.csv')
        agg=dict(month=month,reduction_pct=100*(sched-ver).mean()/sched.mean(),scheduled_excess=(sched-ctrl).mean(),remaining_excess=(ver-ctrl).mean(),avoided_excess_pct=100*(sched-ver).mean()/(sched-ctrl).mean(),saving_days=int((sched>ver).sum()))
        summary.append(agg)
        print(agg)
        pairs=pd.read_csv(out/'paired.csv')
        print(pairs[((pairs.scenario=='false_positive')&(pairs.comparator=='scheduled_hpa')|(pairs.scenario=='accurate')&(pairs.comparator=='reactive'))&pairs.metric.isin(['slo_pct','eval_pod_minutes'])].to_string(index=False))
    pd.DataFrame(summary).to_csv(ROOT/'results/rees_excess_summary.csv',index=False)
    (args.paper/'rees_table.tex').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
