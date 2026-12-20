"""Aggregate monthly REES46 event records. Never output user or session IDs."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("month",type=int,choices=[10,11,12,1,2])
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    start=pd.Timestamp(2019 if a.month>=10 else 2020,a.month,1)
    index=pd.date_range(start,periods=start.days_in_month*1440,freq="min",tz="UTC")
    tally=pd.DataFrame(0,index=index,columns=['view','cart','remove_from_cart','purchase'],dtype='int64')
    rows=bad=outside=0
    first=last=None
    for chunk in pd.read_csv(a.source,usecols=['event_time','event_type'],chunksize=250000):
        rows+=len(chunk)
        times=pd.to_datetime(chunk.event_time,format='%Y-%m-%d %H:%M:%S UTC',errors='coerce',utc=True)
        bad+=int(times.isna().sum())
        first=times.min() if first is None else min(first,times.min())
        last=times.max() if last is None else max(last,times.max())
        assert chunk.event_type.isin(tally.columns).all()
        eligible=times.dt.floor('min').isin(index)
        outside+=int((~eligible & times.notna()).sum())
        g=chunk[eligible].groupby([times[eligible].dt.floor('min'),'event_type']).size().unstack(fill_value=0)
        tally.loc[g.index,g.columns]+=g
    assert rows==tally.sum().sum()+bad+outside
    assert not bad and not outside
    info=dict(sha256=hashlib.file_digest(a.source.open('rb'),'sha256').hexdigest(),rows=rows,by_type=tally.sum().to_dict(),first=str(first),last=str(last),bad_timestamps=bad,outside_month=outside)
    tally['count']=tally.sum(axis=1)
    info.update(empty_minutes=int((tally['count']==0).sum()),max_count=int(tally['count'].max()),median_count=float(tally['count'].median()))
    print(info)
    (a.out/'audit.json').write_text(json.dumps(info,indent=2))
    tally.to_csv(a.out/'minutes.csv',index_label='utc')
    tally.resample('D').sum().to_csv(a.out/'days.csv',index_label='utc')
    # Fixed daily clock window, before inspecting the event period. 12:00 to 13:49 UTC.
    selected=[]
    for day,part in tally.groupby(tally.index.day):
        x=part.iloc[720:830]['count'].to_numpy()
        assert len(x)==110 and x[:60].mean()>0
        selected.append(pd.DataFrame(dict(day=day,minute=range(110),utc=part.index[720:830],events=x,rpm=x*360/x[:60].mean())))
    windows=pd.concat(selected,ignore_index=True)
    windows.to_csv(a.out/'windows.csv',index=False)
    print(windows.groupby('day').events.agg(['min','mean','max']).to_string())
if __name__=='__main__':main()
