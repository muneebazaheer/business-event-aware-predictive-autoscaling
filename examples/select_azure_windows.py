"""Select 10 distinct HTTP function windows from Azure days 11–13 by pre-period only."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    windows=[(11,0),(11,240),(11,480),(11,720),(12,0),(12,240),(12,480),(13,0),(13,240),(13,480)]
    candidates={w:[] for w in windows}
    for day in sorted({w[0] for w in windows}):
        offsets=[w[1] for w in windows if w[0]==day]
        columns=['HashFunction','Trigger']+[str(i+1) for off in offsets for i in range(off,off+110)]
        file=a.dataset/f'invocations_per_function_md.anon.d{day:02d}.csv'
        for chunk in pd.read_csv(file,usecols=columns,chunksize=1500):
            chunk=chunk[chunk.Trigger.str.lower().eq('http')]
            for off in offsets:
                vals=chunk[[str(i+1) for i in range(off,off+110)]].to_numpy(dtype=float)
                pre=vals[:,:60]; mean=pre.mean(axis=1)
                good=(mean>=200)&(mean<=600)&(pre.min(axis=1)>0)&(pre.std(axis=1)<=.8*mean)&np.isfinite(vals).all(axis=1)&(vals>=0).all(axis=1)
                for fid,v,m in zip(chunk.HashFunction[good],vals[good],mean[good]):
                    candidates[(day,off)].append((str(fid),v.copy(),float(m)))
        print(day,[len(candidates[day,o]) for o in offsets],flush=True)
    used=set(); records=[]; meta=[]
    for seed,(day,off) in enumerate(windows,200):
        eligible=[c for c in candidates[day,off] if c[0] not in used]
        if not eligible: raise RuntimeError(f'No eligible window on day {day} offset {off}')
        fid,vals,premean=min(eligible,key=lambda c:hashlib.sha256(c[0].encode()).hexdigest())
        used.add(fid)
        meta.append(dict(seed=seed,day=day,offset=off,function_hash=fid,warmup_mean=premean,scale=360/premean,raw_max=vals.max()))
        records.extend(dict(seed=seed,minute=i,rpm=round(v*360/premean,6),raw_invocations=v) for i,v in enumerate(vals))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(a.output,index=False)
    pd.DataFrame(meta).to_csv(a.output.with_name('azure_window_manifest.csv'),index=False)
if __name__=='__main__':main()
