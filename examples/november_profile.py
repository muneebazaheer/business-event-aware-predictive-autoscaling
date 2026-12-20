"""Descriptive calendar contrast based on raw activity. No simulated arrivals are used."""
from pathlib import Path
import pandas as pd
import json
import numpy as np
root=Path(__file__).resolve().parents[1]/'results/rees_2019_11'
m=pd.read_csv(root/'minutes.csv',parse_dates=['utc']).set_index('utc')
w=pd.read_csv(root/'windows.csv')
assert len(m)==43200 and m.index.is_unique
assert m['count'].sum()==json.loads((root/'audit.json').read_text())['rows']
assert m['count'].eq(m[['view','cart','remove_from_cart','purchase']].sum(axis=1)).all()
daily=m.groupby(m.index.day)['count'].sum()
window=w.groupby('day').events.sum()
stats=pd.DataFrame({'all_day_actions':daily,'window_actions':window,'warmup_actions':w[w.minute<60].groupby('day').events.sum(),'evaluation_actions':w[w.minute>=60].groupby('day').events.sum()})
fridays=stats.loc[[1,8,15,22,29]].copy()
earlier=fridays.iloc[:4].mean()
fridays.loc['earlier_mean']=earlier
fridays.loc['relative_difference_pct']=100*(fridays.loc[29]/earlier-1)
fridays.to_csv(root/'friday_comparison.csv',index_label='november_day')
print(fridays.to_string())
print('Largest day:',daily.idxmax(),daily.max(),'empty:',m[m['count']==0].index)
print('Pooled counts:',sum(json.loads(f.read_text())['rows'] for f in root.parent.glob('rees_????_??/audit.json')))
