from pathlib import Path
import re,sys
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]; res=root/'results'
out=Path(sys.argv[1]); fig=out/'figures'
fig.mkdir(parents=True,exist_ok=True)
pilot=pd.read_csv(res/'revision_pilot/trials.csv' if (res/'revision_pilot/trials.csv').exists() else res/'pilot_trials.csv')
trace=pd.read_csv(res/'r1_trace/trials.csv' if (res/'r1_trace/trials.csv').exists() else res/'trace_trials.csv')
def load(k):
    d=pd.read_json(res/('r1_'+k)/'trials.jsonl',lines=True,precise_float=True) if (res/('r1_'+k)/'trials.jsonl').exists() else pd.read_csv(res/(k+'_trials.csv'))
    return d.drop_duplicates(['scenario','seed','policy','target','min_replicas','headroom'])
pareto=load('pareto'); sens=load('sensitivity')
pol=['reactive','scheduled_hpa','beapas_verified','oracle_lookahead']
names=['Reactive','Scheduled + reactive','Verified BEAPAS','Look-ahead']
scs=['accurate','underestimated','overestimated','late_notice','false_positive','unannounced','no_campaign']
def ci(x):
    x=np.asarray(x);m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return m,m-h,m+h
def tab(d,caption,label):
    rows=[]
    for sc in scs:
        if sc not in d.scenario.values:continue
        vals=[]
        for p in pol:
            q=d[(d.scenario==sc)&(d.policy==p)]
            vals.append(f'{q.slo_pct.mean():.2f} / {q.eval_pod_minutes.mean():.1f}')
        rows.append(sc.replace('_',' ').capitalize()+' & '+' & '.join(vals)+r'\\')
    return r'\begin{table*}[t]\centering\footnotesize\caption{'+caption+r'}\label{'+label+r'}\begin{tabular}{@{}lrrrr@{}}\toprule Scenario & Reactive & Scheduled + reactive & Verified BEAPAS & Look-ahead\\\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}\end{table*}'+'\n'
valid=[sc for sc in scs if len(pareto[pareto.scenario==sc])==240]
f,axs=plt.subplots(2,4,figsize=(11,5.8),squeeze=False)
for ax,sc in zip(axs.flat,valid):
    g=pareto[pareto.scenario==sc].groupby(['policy','target','min_replicas','headroom'])[['slo_pct','eval_pod_minutes']].mean().reset_index()
    for p,n,c,m in zip(pol,names,['#486987','#b27424','#197c67','#7160a8'],['o','s','D','^']):
        q=g[g.policy==p].sort_values(['eval_pod_minutes','slo_pct']);x=q.eval_pod_minutes.to_numpy();y=q.slo_pct.to_numpy()
        ax.scatter(x,y,c=c,marker=m,s=20,alpha=.6)
        inds=[];best=float('inf')
        for i,v in enumerate(y):
            if v<best-1e-9:inds.append(i);best=v
        ax.plot(x[inds],y[inds],color=c,marker=m,label=n,lw=1,ms=3)
    ax.set_title(sc.replace('_',' ').title(),fontsize=10);ax.grid(alpha=.2);ax.set_xlabel('Pod-minutes',fontsize=9);ax.set_ylabel('SLO violations (%)',fontsize=9)
for ax in list(axs.flat)[len(valid):]:ax.axis('off')
h,l=axs.flat[0].get_legend_handles_labels();f.legend(h,l,loc='upper center',ncol=4,frameon=False,fontsize=9)
f.tight_layout(rect=[0,0,1,.92]);f.savefig(fig/'r1_pareto.pdf',bbox_inches='tight');plt.close(f)
# Two-panel trace result figure
f,axs=plt.subplots(1,2,figsize=(9,3.3))
order=['accurate','underestimated','false_positive','no_campaign']
for ax,metric,ylabel in zip(axs,['slo_pct','eval_pod_minutes'],['SLO violations (%)','Allocated pod-minutes']):
    for i,(p,c) in enumerate(zip(pol,['#486987','#b27424','#197c67','#7160a8'])):
        q=trace[trace.policy==p].groupby('scenario')[metric].agg(['mean','std']).reindex(order)
        ax.bar(np.arange(4)+(i-1.5)*.19,q['mean'],.18,label=names[i],color=c,yerr=q['std']*t.ppf(.975,9)/np.sqrt(10),capsize=2)
    ax.set_xticks(range(4),['Accurate','Underest.','False pos.','No event']);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2)
h,l=axs[0].get_legend_handles_labels();f.legend(h,l,loc='upper center',ncol=4,frameon=False,fontsize=8);f.tight_layout(rect=[0,0,1,.87]);f.savefig(fig/'r1_trace.pdf');plt.close(f)
log=pd.read_csv(res/'r1_verification/timeline.csv' if (res/'r1_verification/timeline.csv').exists() else res/'verification_timeline.csv');d=log[(log.seed==100)&(log.scenario=='delayed_accurate')&(log.time.between(4500,6000))]
f,axs=plt.subplots(2,1,figsize=(7.4,3.7),sharex=True)
for pol,c,label in [('scheduled_hpa','#b27424','Scheduled + reactive'),('beapas_verified','#197c67','Binary verification'),('proportional','#7160a8','Proportional')]:
    q=d[d.policy==pol];axs[0].step(q.time/60,q.target,where='post',color=c,label=label,lw=1.5)
q=d[d.policy=='beapas_verified']
axs[1].plot(q.time/60,q.rps*60,color='#486987',lw=1.5,label='Observed trailing-minute demand')
for ax in axs:
    ax.axvline(80,color='gray',ls='--',lw=1);ax.axvline(84,color='black',ls=':',lw=1);ax.axvspan(84,94,color='#d7e4ed',alpha=.5);ax.grid(alpha=.18)
axs[0].set_ylabel('Requested replicas');axs[1].set_ylabel('Requests/min');axs[1].set_xlabel('Simulation minute');axs[0].legend(fontsize=8,loc='upper right');axs[1].legend(fontsize=8,loc='upper right')
f.tight_layout();f.savefig(fig/'r1_verification_timeline.pdf');plt.close(f)
