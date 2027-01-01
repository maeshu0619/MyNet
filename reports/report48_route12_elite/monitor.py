"""Episode-end replay telemetry; never invent a new physical RD observation."""
import csv,json,os,tempfile
from pathlib import Path


def render(previous,root,records,validations):
    previous(root,records,validations)
    rows=[]
    for record in records:
        for i,item in enumerate(record.get('elite_replay',{}).get('updates',[])):
            row=dict(training_step=record['training_step'],episode=record['curve'],replay_index=i,
                optimizer_updates=record['optimizer_updates'],**{k:item.get(k)for k in
                    ('kind','q','source_curve','updated','optimizer_loss','seconds','new_actual')})
            row['details_json']=json.dumps(item,sort_keys=True);rows.append(row)
    if not rows:return
    root=Path(root);destination=root/'Elite_replay.csv';tmp=destination.with_suffix('.tmp')
    with tmp.open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(tmp,destination)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for kind in ('observer','heads'):
        items=[r for r in rows if r['kind']==kind and r['updated']and r['optimizer_loss']is not None]
        if items:axes[0].scatter([r['training_step']for r in items],[r['optimizer_loss']for r in items],label=kind,s=15)
    for record in records:
        for item in record.get('elite_replay',{}).get('updates',[]):
            if item.get('kind')!='heads'or not item.get('updated'):continue
            after={v['id']:v['log_probability']for v in item.get('after',{}).get('positive_actions',[])}
            for before in item.get('before',{}).get('positive_actions',[]):
                if before['id']in after:axes[1].scatter(record['training_step'],after[before['id']]-before['log_probability'],s=15,c='tab:blue')
    axes[0].set_title('Actual supervised replay optimizer loss (not BD)');axes[0].legend()
    axes[1].set_title('Positive action log probability change per replay');axes[1].axhline(0,color='gray',lw=.7)
    for ax in axes:ax.set_xlabel('Actual cumulative Training Step')
    fig.tight_layout();handle,name=tempfile.mkstemp(dir=root,suffix='.png');os.close(handle)
    try:fig.savefig(name);os.replace(name,root/'Elite_replay.png')
    finally:
        plt.close(fig)
        if os.path.exists(name):os.unlink(name)
