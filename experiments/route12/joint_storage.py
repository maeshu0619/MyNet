"""Content-addressed immutable events; small checkpoints reference exact history."""
import hashlib,json,csv,os,time
from pathlib import Path
from utils.bdrate.io import json_safe

FIELDS=('step','episode','episode_step','seconds','optimizer_step_calls','optimizer_calls_cumulative','joint_stage','family','keep','new_actual','reused','loss','com','geom','measured_rd','d1_cost','d2_cost','policy_first','policy_second','scorer','rank','epsilon','temperature','entropy','grad_first','grad_second','update_first','update_second','first_seconds','candidate_actual_seconds','candidate_features_seconds','native_seconds','backward_seconds','optimizer_seconds','new_plans','new_success','regret','lr_first','lr_second','io_event_seconds','io_checkpoint_seconds','io_csv_seconds')

def event_file(root,row):
    raw=json.dumps(json_safe(row),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    name=f"events/{int(row['step']):08d}_{hashlib.sha256(raw).hexdigest()}.json"
    p=Path(root)/name;p.parent.mkdir(exist_ok=True)
    if p.exists() and p.read_bytes()!=raw:raise ValueError('Immutable event artifact corrupted')
    if not p.exists():
        temp=p.with_suffix('.tmp');temp.write_bytes(raw);os.replace(temp,p)
    return name

def load_history(root,paths):
    rows=[]
    for i,name in enumerate(paths,1):
        p=Path(root)/name;raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=p.stem.split('_',1)[1]:raise ValueError('Event content hash mismatch')
        row=json.loads(raw)
        if int(row['step'])!=i:raise ValueError('Event step gap/duplicate')
        rows.append(row)
    return rows

def append_csv(path,row):
    path=Path(path);header=not path.exists() or not path.stat().st_size
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
        if header:w.writeheader()
        w.writerow(row);f.flush()

def rebuild_csv(path,history):
    path=Path(path);tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(history)
    os.replace(tmp,path)


def compact(row):
    """Keep scalar telemetry in RAM; full nested evidence stays in immutable events."""
    return {k:v for k,v in row.items() if not isinstance(v,(dict,list,tuple))}
