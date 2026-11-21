"""Read an immutable byte snapshot of a live log; write only a new directory."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--log',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    raw=a.log.read_bytes();lines=raw.decode(errors='replace').splitlines()
    rows=[];predictions=[];timings=[];value=None;validation=[]
    for line in lines:
        try:
            if line.startswith('CompressionConditionStep: '):rows.append(json.loads(line.split(': ',1)[1]))
            if line.startswith('ConditionalValueLearning: '):value=json.loads(line.split(': ',1)[1])
            if line.startswith('CompressionConditionValidation: '):validation.append(json.loads(line.split(': ',1)[1]))
        except json.JSONDecodeError:continue
        if line.startswith('StepLoss ') and rows:
            m=re.search(r'L_com=([-+\d.eE]+), bit=([-+\d.eE]+)',line)
            if m:predictions.append(dict(step=rows[-1]['step'],actual=rows[-1]['actual_percent'],raw_logged=float(m[1]),pred=float(m[2]),condition=rows[-1]['condition']))
        if line.startswith('StepTiming '):timings.append({k:float(v) for k,v in re.findall(r'([a-z_]+)=([-+\d.]+)(?:s|,)',line)})
    def group(items):
        return dict(n=len(items),actual_mean=float(np.mean([r['actual_percent'] for r in items])),
            geometry_mean=float(np.mean([r['precodec_geometry'] for r in items])),
            negative=sum(r['actual_percent']<0 for r in items),minus_five=sum(r['actual_percent']<=-5 for r in items),
            best_actual=min(r['actual_percent'] for r in items),noop=sum(not any(r['counts'].values()) for r in items),
            ratios_percent={op:100.*float(np.mean([r['ratios'][op] for r in items])) for op in ('Add','Prune','Adjust')})
    result=dict(log=str(a.log),snapshot_sha256=hashlib.sha256(raw).hexdigest(),snapshot_bytes=len(raw),
        measured_steps=len(rows),first_100=group(rows[:100]),last_300=group(rows[-300:]),conditions={},prediction={},
        latest_value_learning=value,latest_validation=validation[-6:])
    for ae,sr in ((1,0),(0,1),(1,1),(0,2),(1,2),(0,3)):
        subset=[r for r in rows[-600:] if (r['condition']['scale_ae'],r['condition']['scale_sr'])==(ae,sr)]
        if subset:result['conditions'][str((ae,sr))]=group(subset)
    for key,items in [('all',predictions),('last300',predictions[-300:])]:
        x=np.asarray([r['actual'] for r in items]);y=np.asarray([r['pred'] for r in items])
        result['prediction'][key]=dict(n=len(items),mae=float(np.abs(x-y).mean()),bias=float((y-x).mean()),
            correlation=float(np.corrcoef(x,y)[0,1]),example=items[-3:])
    result['timing_samples']=len(timings)
    result['timing_last6_mean']={k:float(np.mean([v[k] for v in timings[-6:] if k in v])) for k in set().union(*(v.keys() for v in timings[-6:]))}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2))
    (a.out/'measured_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({k:result[k] for k in ('measured_steps','first_100','last_300','conditions','timing_last6_mean')},indent=2))

if __name__=='__main__':main()
