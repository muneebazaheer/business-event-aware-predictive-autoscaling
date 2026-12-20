"""Generate exact expected-cost descriptive mixtures, paired intervals and paper figures."""
from pathlib import Path
import argparse,itertools
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('paper',type=Path);a=p.parse_args()
    out=ROOT/'results/r2_supplement'; retail=ROOT/'results/r2_retail';fig=a.paper/'figures';fig.mkdir(exist_ok=True)
    d=pd.read_csv(ROOT/'results/pareto_trials.csv')
    fields=['target','min_replicas','headroom']
    g=d.groupby(['scenario','policy',*fields])[['slo_pct','eval_pod_minutes']].mean().reset_index()
    rows=[]
    for scenario,gg in g.groupby('scenario'):
        policies=['reactive','scheduled_hpa','beapas_verified','oracle_lookahead']
        x=gg[gg.policy.isin(policies)]
        ranges=x.groupby('policy').eval_pod_minutes.agg(['min','max'])
        lo,hi=ranges['min'].max(),ranges['max'].min()
        if hi<lo: continue
        B=(lo+hi)/2
        for policy,zz in x.groupby('policy'):
            options=[]
            for l,h in itertools.combinations_with_replacement(zz.to_dict('records'),2):
                if l['eval_pod_minutes']>h['eval_pod_minutes']:l,h=h,l
                cl,ch=l['eval_pod_minutes'],h['eval_pod_minutes']
                if cl-1e-9<=B<=ch+1e-9:
                    w=(B-cl)/(ch-cl) if ch>cl else 0
                    y=(1-w)*l['slo_pct']+w*h['slo_pct']
                    options.append((y,w,l,h))
            y,w,l,h=min(options,key=lambda o:o[0])
            rows.append(dict(scenario=scenario,policy=policy,budget=B,estimated_slo_pct=y,weight_high=w,low_cost=l['eval_pod_minutes'],high_cost=h['eval_pod_minutes'],low_setting=str(tuple(l[f] for f in fields)),high_setting=str(tuple(h[f] for f in fields))))
    df=pd.DataFrame(rows);df.to_csv(out/'equal_expected_cost_mixtures.csv',index=False)
    print(df.pivot(index=['scenario','budget'],columns='policy',values='estimated_slo_pct').round(3).to_string())
    full=out/'full_fixed_trials.csv'
    if full.exists():
        f=pd.read_csv(full); records=[]
        metrics=['slo_pct','eval_pod_minutes','eval_p95_latency_completed_s','eval_p99_latency_completed_s','ready_at_planned_onset','pre_slo_pct','event_slo_pct','post_slo_pct']
        for (scenario,policy),z in f.groupby(['scenario','policy']):
            for m in metrics:
                x=z[m].dropna();n=len(x);hw=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
                records.append(dict(scenario=scenario,policy=policy,metric=m,n=n,mean=x.mean(),sd=x.std(ddof=1),lo=x.mean()-hw,hi=x.mean()+hw))
        pd.DataFrame(records).to_csv(out/'full_fixed_ci.csv',index=False)
    r=pd.read_csv(retail/'retail_store_day.csv');r=r[r.split=='evaluation']
    sel=pd.read_csv(retail/'retail_selected.csv');sel=sel[sel.split=='evaluation']
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig1,ax=plt.subplots(figsize=(5.5,3.4),layout='constrained')
    ax.scatter(r.predicted_ratio,r.actual_ratio,s=10,alpha=.22,c='#2171b5',linewidths=0,label='Eligible store-days (n=992)')
    ax.scatter(sel.predicted_ratio,sel.actual_ratio,s=26,marker='D',color='#c44e21',label='Hash-selected replay days (n=10)')
    lim=max(r.actual_ratio.max(),r.predicted_ratio.max()); ax.plot([0,lim],[0,lim],color='#555555',linestyle='--',linewidth=1,label='Perfect agreement')
    ax.set(xlabel='Predicted sales / normal-day baseline',ylabel='Observed sales / normal-day baseline',xlim=(0,lim),ylim=(0,lim));ax.legend(loc='upper left',fontsize=7)
    ax.grid(alpha=.17);fig1.savefig(fig/'r2_retail_calibration.pdf');plt.close(fig1)
    timing=pd.read_csv(out/'timing_full_trials.csv');z=timing[timing.policy=='beapas_verified'].groupby(['startup','interval','lead']).slo_pct.mean().unstack()
    fig2,ax=plt.subplots(figsize=(5.0,4.3),layout='constrained')
    im=ax.imshow(z.values,cmap='YlOrRd',norm=plt.matplotlib.colors.LogNorm(vmin=.7,vmax=40),aspect='auto')
    ax.set_xticks(range(3),['0','2','5']);ax.set_yticks(range(12),[f'{int(s)} / {int(i)}' for s,i in z.index]);ax.set_xlabel('Notice before event (min)');ax.set_ylabel('Startup / decision interval (s)')
    for i in range(len(z)):
        for j in range(3):
            v=z.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>10 else '#202020',fontsize=8)
    fig2.colorbar(im,ax=ax,label='Mean SLO violations (%)');fig2.savefig(fig/'r2_timing_heatmap.pdf');plt.close(fig2)
if __name__=='__main__':main()
