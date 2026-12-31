"""Completed Episode means at actual cumulative environment steps, joint-only."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .safe_monitor import read,png
from .validation_guard import preserve_rng

def finite(value):
    try:return math.isfinite(float(value))
    except (ValueError,TypeError):return False

def episodes(history,length,*,extra_metrics=()):
    groups={}
    for r in history:groups.setdefault(int(r.get('episode',(int(r['step'])-1)//length+1)),[]).append(r)
    out=[]
    for ep,rows in sorted(groups.items()):
        # Only complete, unique consecutive real environment steps.
        ids=[int(r['step']) for r in rows]
        if len(rows)!=length or len(set(ids))!=length or ids!=list(range(ids[0],ids[0]+length)):continue
        valid_rows=[r for r in rows if str(r.get('valid',True)).lower() not in ('false','0','invalid')]
        row=dict(episode=ep,step=ids[-1],episode_steps=len(rows),valid_episode_steps=len(valid_rows),optimizer_calls_cumulative=rows[-1].get('optimizer_calls_cumulative'))
        for key in set(extra_metrics)|{'loss','com','geom','measured_rd','epsilon','temperature','seconds','scorer','rank','policy_first','policy_second'}:
            values=[float(r[key]) for r in valid_rows if finite(r.get(key))]
            row[key]=float(np.mean(values)) if values else None;row[key+'_valid_steps']=len(values)
        row['joint_stages']=','.join(map(str,sorted({r.get('joint_stage',0) for r in rows})))
        out.append(row)
    return out

@preserve_rng
def render(root):
    root=Path(root);rows=read(root/'episodes.csv');valid=read(root/'validation.csv')
    cfg=json.loads((root/'config.json').read_text());h=cfg['horizon']
    bounds=sorted(set([cfg.get('joint_core_after',.1)*h]+[v*h for v in cfg.get('joint_boundaries',(.2,.4))]))
    groups={'compression':['com'],'geometry':['geom'],'measured_rd':['measured_rd','d1_cost','d2_cost'],
      'total_loss':['loss'],'learning_losses':['policy_first','policy_second','scorer','rank'],
      'exploration':['epsilon','temperature'],'gradients':['grad_first','grad_second','update_first','update_second'],
      'time':['seconds','first_seconds','candidate_actual_seconds','optimizer_seconds'],
      'actions':['keep','new_success','new_plans']}
    if rows and 'episode_steps' not in rows[0]:
        rows=episodes(read(root/'training.csv'),cfg['steps'],extra_metrics=tuple(k for ks in groups.values() for k in ks))
    for name,keys in groups.items():
        fig,ax=plt.subplots(figsize=(10,4))
        for key in keys:
            points=[(float(r['step']),float(r[key])) for r in rows if finite(r.get(key))]
            if points:ax.plot(*zip(*points),'.-',label=key+' (Episode mean)')
        last=max([float(r['step']) for r in rows]+[0.])
        for b in bounds:
            if math.ceil(b)+1<=last:ax.axvline(math.ceil(b)+1,color='grey',ls=':',alpha=.4)
        ax.set_xlabel('Training Step (completed environment steps)');ax.set_ylabel('Episode mean');ax.grid(alpha=.2)
        if ax.lines and any(not x.get_label().startswith('_') for x in ax.lines):ax.legend()
        fig.tight_layout();png(fig,root/(name+'.png'))
    fig,ax=plt.subplots(figsize=(10,4))
    for k in ('d1','d2','dev_d1','dev_d2'):
        points=[(float(r['step']),float(r[k])) for r in valid if finite(r.get(k))]
        if points:ax.plot(*zip(*points),'.',label=k)
    ax.set_xlabel('Training Step');ax.set_ylabel('BD-rate (%)');ax.grid(alpha=.2)
    if ax.lines:ax.legend()
    fig.tight_layout();png(fig,root/'validation.png')
    # Legacy filenames contain the same Episode means and step units.
    import shutil
    for target in ('epi_loss.png','step_loss.png'):
        import os,tempfile
        fd,tmp=tempfile.mkstemp(dir=root,suffix='.png');os.close(fd)
        try:shutil.copyfile(root/'total_loss.png',tmp);os.replace(tmp,root/target)
        finally:Path(tmp).unlink(missing_ok=True)
