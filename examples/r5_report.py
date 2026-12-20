"""Audit paired data and regenerate tables, confidence intervals and figures."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1]/'results'
O=R/'r5'
KEY=['scenario','seed','policy','target','min_replicas','headroom']
C='eval_pod_minutes'
V='slo_pct'
FIELDS=[V,C,'pre_slo_pct','event_slo_pct','post_slo_pct','eval_p95_latency_completed_s',
        'eval_p99_latency_completed_s','ready_at_planned_onset']
SC={'accurate':'Accurate','underestimated':'Underestimated','overestimated':'Overestimated',
    'late_notice':'Late notice','false_positive':'False positive','unannounced':'Unannounced','no_campaign':'No campaign'}
PN={'reactive':'Reactive','scheduled_hpa':'Scheduled','beapas_verified':'BEAPAS',
    'no_guardrail':'No floor','history_linear':'Linear trend','aapa_reconstructed':'Reconstructed AAPA',
    'proportional':'Proportional','oracle_lookahead':'Rate look-ahead','peak_oracle':'Peak oracle'}
def audit(a,b,n):
    d=a.merge(b,on=KEY,validate='1:1')
    assert len(d)==n
    rows=[]
    for f in FIELDS+['eval_generated','eval_completed_by_end','eval_confirmed_slo_violations']:
        delta=(d[f+'_x']-d[f+'_y']).abs()
        assert delta.notna().all() and delta.max()<1e-7,(f,delta.max())
        rows.append(dict(n=n,field=f,max_abs_diff=delta.max()))
    return rows
def stats(x):
    m=x.mean();sd=x.std(ddof=1);n=len(x)
    h=t.ppf(.975,n-1)*sd/np.sqrt(n)
    return dict(n=n,mean=m,sd=sd,low=m-h,high=m+h)
def frontier(g):
    g=g.sort_values([C,V]).drop_duplicates([C])
    return g[g[V]<g[V].cummin().shift(fill_value=np.inf)]
def paired(data,study):
    for sc,g in data.groupby('scenario'):
        for f in FIELDS:
            p=g.pivot(index='seed',columns='policy',values=f)
            assert len(p)==20 and p.notna().all().all()
            for name in p:
                if name!='beapas_verified':
                    yield dict(study=study,scenario=sc,comparator=name,metric=f,
                               **stats(p.beapas_verified-p[name]))
def analyse(paper):
    g=pd.read_csv(O/'grid.csv')
    h=pd.read_csv(O/'holdout.csv')
    d=pd.read_csv(O/'direct.csv')
    assert len(g)==3360 and len(h)==8960 and len(d)==200
    assert not h.duplicated(KEY).any() and h.groupby([k for k in KEY if k!='seed']).seed.nunique().eq(20).all()
    match=d[d.policy!='peak_oracle']
    peak=d[d.policy=='peak_oracle']
    old=pd.read_csv(R/'r2_supplement/full_fixed_trials.csv').assign(headroom=0)
    audits=audit(g,pd.read_csv(R/'pareto_trials.csv'),1680)+audit(g,old[old.policy!='lookahead_startup'],490)+audit(h,match,60)
    pd.DataFrame(audits).to_csv(O/'parity.csv',index=False)
    assert len(match)==60 and match[C].eq(210).all()
    assert len(peak)==140 and np.allclose(peak[V],peak.floor_pct)
    fixed=pd.concat([h.query('target==.7 and min_replicas==2 and headroom==0'),peak],ignore_index=True)
    assert len(fixed)==1260
    fix=fixed.groupby(['scenario','policy'])[FIELDS].mean()
    fix.to_csv(O/'fixed_means.csv')
    ci=[dict(scenario=s,policy=p,metric=f,**stats(z[f])) for (s,p),z in fixed.groupby(['scenario','policy']) for f in FIELDS]
    pd.DataFrame(ci).to_csv(O/'fixed_ci.csv',index=False)
    comparison=pd.DataFrame([*paired(fixed,'fixed'),*paired(d[d.scenario=='accurate'],'matched_and_oracle')])
    comparison.to_csv(O/'paired.csv',index=False)
    pts=h.groupby([k for k in KEY if k!='seed'])[[C,V]].mean().reset_index()
    pts.to_csv(O/'settings.csv',index=False)
    front=pd.concat([frontier(z) for _,z in pts.groupby(['scenario','policy'])])
    front.to_csv(O/'fronts.csv',index=False)
    # Hindsight optimum over the measured 8 x 8 actions, never a deployable policy.
    budgets=[]
    for (sc,k),z in h.groupby(['scenario','seed']):
        b=z.query("policy=='beapas_verified' and target==.7 and headroom==0 and min_replicas==2").iloc[0]
        for label,cap in [('BEAPAS',b[C]),('210',210)]:
            best=z[z[C]<=cap].sort_values([V,C,'policy','target','min_replicas','headroom']).iloc[0]
            budgets.append(dict(cap_type=label,cap=cap,**best.to_dict()))
    bests=pd.DataFrame(budgets)
    bests.to_csv(O/'hindsight.csv',index=False)
    bests.groupby(['cap_type','scenario'])[[C,V]].mean().to_csv(O/'hindsight_means.csv')
    print(comparison.query("scenario=='false_positive' and comparator=='scheduled_hpa'").head(2))
    print(bests.query("scenario=='accurate'").groupby('cap_type')[[C,V]].mean())
    print(d.groupby('policy')[[C,V,'ready_at_planned_onset']].mean())
    lines=[r'\begin{table*}[p]\centering\footnotesize',
      r'\caption{Synthetic holdout means across 20 paired seeds per scenario. All, pre, event and post are confirmed violations (\%) over the full evaluation and its three planned windows. Cost is allocated pod-minutes. Latencies are per-run percentiles in seconds for completed requests. Ready counts exclude warming replicas at minute 80. The two privileged methods use future information.}\label{tab:all}',
      r'\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.00}',
      r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule',
      r'Scenario & Policy & All & Cost & Pre & Event & Post & p95 & p99 & Ready\\']
    for s,title in SC.items():
        lines.append(r'\midrule')
        for j,(p,name) in enumerate(PN.items()):
            v=fix.loc[(s,p)]
            fmt=[f'{v[f]:.3f}' if i in (0,2,3,4,5,6) else f'{v[f]:.2f}' for i,f in enumerate(FIELDS)]
            lines.append(' & '.join([title if j==0 else '',name]+fmt)+r'\\')
    lines.append(r'\bottomrule\end{tabular*}\end{table*}')
    (paper/'full_results.tex').write_text('\n'.join(lines)+'\n')
    z=d.query("scenario=='accurate'").groupby('policy')[FIELDS].mean()
    cap=bests.query("scenario=='accurate' and cap_type=='210'")[FIELDS].mean()
    z.loc['grid_best']=cap
    z.to_csv(O/'matched_means.csv')
    lines=[]
    for p in ['reactive','scheduled_hpa','beapas_verified','grid_best','peak_oracle']:
        v=z.loc[p]
        lines.append(' & '.join([PN.get(p,'Grid oracle'),f'{v[V]:.3f}',f'{v[C]:.2f}',f'{v.ready_at_planned_onset:.2f}'])+r'\\')
    (paper/'matched.tex').write_text('\n'.join(lines)+'\n')
    plot(paper,pts,front)
def plot(paper,pts,front):
    colors=['#34465b','#dc7626','#00776c','#af385e','#7554ae','#89712e','#3494c4','#35409b']
    marks=['o','s','D','X','v','P','^','*']
    fig,axes=plt.subplots(4,2,figsize=(10.8,10.1),layout='constrained')
    for i,(sc,title) in enumerate(SC.items()):
        ax=axes.flat[i]
        ax.set_title(title,loc='left',size=13,weight='bold')
        ax.set_yscale('log')
        ax.set_facecolor('#f7f9fc')
        ax.grid(True,which='major',color='#d6dde6',lw=.7)
        ax.spines[['top','right']].set_visible(False)
        for j,p in enumerate(list(PN)[:-1]):
            a=pts[(pts.scenario==sc)&(pts.policy==p)]
            b=front[(front.scenario==sc)&(front.policy==p)]
            ax.scatter(a[C],a[V],c=colors[j],marker=marks[j],s=17,alpha=.3)
            ax.plot(b[C],b[V],c=colors[j],marker=marks[j],ms=[6,8,5,5,5,5,4,4][j],
                lw=1.3,linestyle=['-','--','-',':','-.','--',':','-.'][j],mfc='none',mew=1.2)
        lo=pts[pts.scenario==sc][V].min();hi=pts[pts.scenario==sc][V].max()
        ticks=[t for t in [.7,.8,.9,1,2,5,10,25,50,100] if lo*.95<=t<=hi*1.05 and (hi<2 or t not in (.8,.9))]
        ax.set_yticks(ticks,labels=[str(t) for t in ticks])
        ax.set_ylim(lo*.93,hi*1.1)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=10)
        if i%2==0:ax.set_ylabel('Violations (%)',fontsize=11)
        if i>=5:ax.set_xlabel('Allocated pod-minutes',fontsize=11)
    ax=axes.flat[-1];ax.axis('off')
    ax.legend([Line2D([0],[0],marker=m,color=c,mfc='none',lw=1.3) for m,c in zip(marks,colors)],
              list(PN.values())[:-1],loc='center',ncol=2,frameon=False,fontsize=11,columnspacing=1.1)
    fig.savefig(paper/'figures/r5_fronts.pdf',bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':analyse(Path(sys.argv[1]))
