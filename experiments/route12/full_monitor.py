"""Measured curves and optimization losses are separate; only observed points plotted."""
from pathlib import Path
import numpy as np
from .safe_monitor import png
from .validation_guard import preserve_rng

def csv_history(root):
    """Scalar graphs from CSV; optional point JSON supplies physical change hashes."""
    import csv,json
    root=Path(root)
    if not (root/'curves.csv').is_file():raise FileNotFoundError(root/'curves.csv')
    def read(path):
        if not path.exists():return []
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        for r in rows:
            for k,v in list(r.items()):
                if v=='':r[k]=None
                elif v in ('True','False'):r[k]=v=='True'
                else:
                    try:r[k]=float(v)
                    except ValueError:pass
        return rows
    records=read(root/'curves.csv');validations=read(root/'validation.csv')
    for r in validations:
        curve=int(r['curve']);tag='initial_development' if curve==0 else f'validation_{curve:06d}'
        r['series']=[json.loads(p.read_text())['summary'] for p in sorted(root.glob(tag+'_*.json'))]
    return records,validations

@preserve_rng
def render(root,records,validations):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    root=Path(root)
    graphs=[('training_d1',records,['d1']),('training_d2',records,['d2']),('training_objective',records,['j_bd']),
        ('validation_d1',validations,['d1']),('validation_d2',validations,['d2']),('validation_objective',validations,['j_bd']),
        ('policy_gradient',records,['pg_loss']),('optimization_loss',records,['optimization_loss']),('auxiliary',records,['aux_loss','scorer_loss','ranking_loss']),
        ('exploration',records,['epsilon','temperature']),('stage',records,['stage']),('parameters',records,['trainable','updated']),
        ('efficiency',records,['seconds','update_seconds']),('actual_calls',records,['new_actual']),('effective_candidates',records,['counterfactual_both_improving_candidates']),
        ('selected_edits',records,['selected_additional_keep_points','selected_bd_both_improving_points'])]
    for name,rows,keys in graphs:
        fig,ax=plt.subplots(figsize=(9,4))
        for key in keys:
            x=[r['training_step'] for r in rows];y=[r.get(key) if r.get(key) is not None else np.nan for r in rows]
            if any(np.isfinite(v) for v in y):ax.plot(x,y,'.-',label=key)
        for i,r in enumerate(records):
            if i and r['stage']!=records[i-1]['stage']:ax.axvline(records[i-1]['training_step'],color='gray',linestyle=':')
        ax.set_xlabel('Training Step (completed quantization conditions)')
        if ax.lines:ax.legend()
        fig.tight_layout();png(fig,root/(name+'.png'))
    values=[r.get('j_bd') for r in records];window=5
    averages=[float(np.mean(values[max(0,i-window+1):i+1])) if all(v is not None for v in values[max(0,i-window+1):i+1]) else np.nan for i in range(len(values))]
    fig,ax=plt.subplots(figsize=(9,4));ax.plot([r['training_step'] for r in records],values,'.',label='raw measured J_BD');ax.plot([r['training_step'] for r in records],averages,label='trailing mean, window=5 completed curves');ax.set_xlabel('Training Step');ax.legend();fig.tight_layout();png(fig,root/'training_objective_mean.png')
    if validations and all(v.get('series') for v in validations):
        first={s['series']:s for s in validations[0].get('series',[])}
        changes=[];physical=[]
        for v in validations:
            changed=sum(sum(a!=b for a,b in zip(s['plan_hashes'],first.get(s['series'],s)['plan_hashes'])) for s in v.get('series',[]))
            changes.append(changed)
            physical.append(sum(sum(a!=b or c!=d for a,b,c,d in zip(s.get('stream_hashes',[]),first.get(s['series'],s).get('stream_hashes',[]),s.get('decoded_hashes',[]),first.get(s['series'],s).get('decoded_hashes',[]))) for s in v.get('series',[])))
        fig,ax=plt.subplots(figsize=(9,4));ax.plot([v['training_step'] for v in validations],changes,'.-',label='greedy final Plan changes vs initial');ax.set_xlabel('Training Step');ax.legend();fig.tight_layout();png(fig,root/'greedy_plan_changes.png')
        fig,ax=plt.subplots(figsize=(9,4));ax.plot([v['training_step'] for v in validations],physical,'.-',label='greedy physical stream or reconstruction changes');ax.set_xlabel('Training Step');ax.legend();fig.tight_layout();png(fig,root/'greedy_physical_changes.png')
