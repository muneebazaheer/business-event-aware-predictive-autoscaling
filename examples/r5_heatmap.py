from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
out=Path(__file__).resolve().parents[1]/'results/r5'
d=pd.read_csv(out/'timing.csv').query("policy=='beapas_verified'")
z=d.groupby(['startup','interval','lead']).slo_pct.mean().unstack()
assert z.shape==(12,7) and z.notna().all().all()
first=z.apply(lambda row: min(row[row<1].index,default=np.nan),axis=1)
print(z.round(3).to_string(),first)
z.assign(minimum_below_one_pct=first).to_csv(out/'lead_summary.csv')
fig,ax=plt.subplots(figsize=(7.6,4.65),layout='constrained')
im=ax.imshow(z.values,cmap='YlGnBu',norm=LogNorm(vmin=.65,vmax=max(20,z.values.max())),aspect='auto')
ax.set_xticks(range(7),list(range(7)))
ax.set_yticks(range(12),[f'{int(s)} / {int(i)}' for s,i in z.index])
ax.set_xlabel('Notice before scheduled onset (min)')
ax.set_ylabel('Startup / decision interval (s)')
for i in range(12):
    for j in range(7):
        v=z.iloc[i,j]
        rgb=np.asarray(im.cmap(im.norm(v))[:3])
        lum=np.dot(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if lum<.19 else '#10151a',
                fontsize=10,weight='bold' if first.iloc[i]==j else 'normal')
    if i in (2,5,8):ax.axhline(i+.5,color='white',lw=1.5)
cb=fig.colorbar(im,ax=ax,label='Mean violations (%)',ticks=[.7,1,2,5,10,20])
cb.ax.set_yticklabels(['0.7','1','2','5','10','20'])
fig.savefig(Path(sys.argv[1])/'figures/r5_timing.pdf')
