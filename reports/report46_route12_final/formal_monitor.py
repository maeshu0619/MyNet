"""Episode-only atomic PNG/CSV reporting, without interpolation or RNG effects."""
import csv,json,math,os,tempfile,collections
from pathlib import Path
from experiments.route12.validation_guard import preserve_rng
from experiments.route12.safe_monitor import png

def action_counts(points):
    groups={name:collections.Counter() for name in ('observer_attempted','root','basic','additional_selected')}
    for p in points:
        for trace in p.get('observer_trace',[]):
            groups['observer_attempted'][trace['operation']]+=int(trace.get('attempted',0))
        for name,field in [('root','root_action'),('basic','first_action')]:
            a=p.get(field) or {};groups[name][a.get('family',a.get('kind','unknown')) if isinstance(a,dict) else str(a)]+=1
        groups['additional_selected'][p.get('family','unknown')]+=1
    return {k:dict(v) for k,v in groups.items()}

def atomic_csv(path,rows):
    path=Path(path);fields=list(dict.fromkeys(k for row in rows for k in row))
    fd,temporary=tempfile.mkstemp(prefix='.'+path.name,dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',newline='') as f:
            if fields:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)

def finite(v):return isinstance(v,(int,float)) and math.isfinite(v)

@preserve_rng
def render(root,records,validations):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from experiments.route9.run import atomic_json
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    good=[];rejected=[]
    for r in records:
        if r.get('valid') and finite(r.get('optimization_loss')) and r.get('training_step')==9*r.get('curve',-1):good.append(r)
        else:rejected.append(dict(curve=r.get('curve'),reason='invalid/incomplete/nonfinite; original record retained'))
    if len({r['training_step'] for r in good})!=len(good):raise ValueError('Duplicate completed Training Step in history')
    metrics=[];actions=[];modules=[]
    for r in good:
        row={k:r.get(k) for k in ['episode','curve','training_step','optimizer_updates','valid_training_steps','curve_loss_observations','optimization_loss','pg_loss','aux_loss','scorer_loss','ranking_loss','d1','d2','j_bd','epsilon','temperature','amount_sigma','stage','trainable','updated','update_seconds','new_actual']}
        row['episode']=r['curve'];row['valid_training_steps']=9;row['curve_loss_observations']=1
        row['weighted_huber_and_sign']=.15*r['scorer_loss'];row['weighted_ranking']=.04*r['ranking_loss'];row['lr_factor']=r.get('lr_factor');metrics.append(row)
        counts=r.get('action_counts')
        if counts is None:
            p=root/f"curve_{r['curve']:06d}.json"
            counts=action_counts(json.loads(p.read_text())['points']) if p.exists() else {}
        for group,values in counts.items():
            for name,count in values.items():actions.append(dict(episode=r['curve'],training_step=r['training_step'],group=group,action=name,count=count))
        for name,g in r.get('gradient_audit',{}).items():
            primary=r.get('primary_pg_audit',{}).get(name,{})
            aux=r.get('auxiliary_gradient_audit',{}).get(name,{})
            post=r.get('post_clip_audit',{}).get(name,{})
            rate_key='observer' if name.startswith('observer.') else name.split('.')[0]
            rate_index={'observer.heads':0,'observer.adapter':1,'observer.encoder':2,'second.scorer':1}.get(name,0)
            rates=r.get('learning_rates',{}).get(rate_key,[])
            modules.append(dict(episode=r['curve'],training_step=r['training_step'],module=name,total=g.get('total'),trainable=g.get('trainable'),
                optimizer_registered=r.get('optimizer_registration',{}).get(name),learning_rate=rates[rate_index] if len(rates)>rate_index else None,
                primary_nonzero=primary.get('nonzero'),primary_norm=primary.get('norm'),auxiliary_nonzero=aux.get('nonzero'),auxiliary_norm=aux.get('norm'),
                raw_norm=g.get('norm'),clipped_norm=post.get('norm'),updated=r.get('updates',{}).get(name),relative_update=r.get('relative_updates',{}).get(name)))
    atomic_csv(root/'Episode_metrics.csv',metrics);atomic_csv(root/'Action_counts.csv',actions);atomic_csv(root/'Module_updates.csv',modules)
    # A whole-curve objective/loss has one observation, not nine fabricated rows.
    definitions=[('Loss',good,['optimization_loss'],'Whole-curve optimization loss (one observation/Episode)'),
        ('Loss_components',good,['pg_loss','aux_loss','scorer_loss','ranking_loss'],'Actual components; scorer=Huber+.25 sign, weighted .15; ranking weighted .04'),
        ('Training_BD',good,['d1','d2'],'Exploratory training BD-rate (%)'),('Training_BD_Objective',good,['j_bd'],'Exploratory measured J_BD (%)'),
        ('Validation_BD',validations,['d1','d2'],'Greedy development BD-rate (%)'),('Validation_BD_Objective',validations,['j_bd'],'Greedy development J_BD (%)'),
        ('Exploration',good,['epsilon','temperature','amount_sigma'],'Exploration probability / base temperature / Amount sigma')]
    for name,rows,keys,label in definitions:
        fig,ax=plt.subplots(figsize=(10,4))
        for key in keys:
            pairs=[(r['training_step'],r[key]) for r in rows if r.get('valid',True) and finite(r.get(key))]
            if pairs:ax.plot([p[0] for p in pairs],[p[1] for p in pairs],'.-',label=key)
        if ax.lines:ax.legend()
        else:ax.text(.5,.5,'Not measured',ha='center',transform=ax.transAxes)
        ax.set_xlabel('Cumulative Training Step (9 per completed Episode)');ax.set_ylabel(label);fig.tight_layout();png(fig,root/(name+'.png'))
    fig,ax=plt.subplots(figsize=(10,4))
    for group in ['root','basic','additional_selected']:
        names=sorted({r['action'] for r in actions if r['group']==group})
        for name in names:
            rows=[r for r in actions if r['group']==group and r['action']==name]
            ax.plot([r['training_step'] for r in rows],[r['count'] for r in rows],'.-',label=group+':'+name)
    if ax.lines:ax.legend(fontsize=7,ncol=3)
    ax.set_xlabel('Cumulative Training Step');ax.set_ylabel('Actual action selections per Episode; not direct voxel counts');fig.tight_layout();png(fig,root/'Action_distribution.png')
    fig,ax=plt.subplots(figsize=(10,4))
    for name in sorted({r['module'] for r in modules}):
        rows=[r for r in modules if r['module']==name and r['updated'] is not None]
        ax.plot([r['training_step'] for r in rows],[r['updated'] for r in rows],'.-',label=name)
    if ax.lines:ax.legend(fontsize=7,ncol=3)
    ax.set_xlabel('Cumulative Training Step');ax.set_ylabel('Parameter elements actually updated');fig.tight_layout();png(fig,root/'Parameter_updates.png')
    atomic_json(root/'plot_manifest.json',dict(rejected_records=rejected,completed_episodes=len(good),training_steps=[r['training_step'] for r in good],
        loss_observations_per_episode=1,loss_definition='pg_loss + aux_loss + .15*(Huber+.25*sign) + .04*ranking_loss',
        validation_positions=[r['training_step'] for r in validations],interpolation=False))
