"""Export separate recorded losses and measured/recalculated BD series."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--run',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[];inputs={};relations=[]
    with (a.data/'bd_history.csv').open()as f:
        for r in csv.DictReader(f):
            if r['cohort']!='development4':continue
            for key in ('d1','d2','j_bd'):
                rows.append(dict(series_id=r['series_id'],step=int(r['training_step']),metric='validation_'+key,value=float(r[key])if r[key]else None,
                    kind='recalculated_saved_physical_bd',source=str(a.data/'bd_history.csv'),checkpoint_sha256=r['checkpoint_sha256']))
    losses=[]
    with (a.data/'observation_history.csv').open()as f:
        for r in csv.DictReader(f):
            for key,kind in [('total_loss','recorded_optimizer_loss'),('full_cloud_val_actual_percent','recorded_single_setting_rate_delta'),('surrogate_pred_bit_percent','recorded_prediction')]:
                losses.append(dict(series_id='observation_174041',step=int(r['training_step']),metric=key,value=float(r[key])if r[key]else None,kind=kind,
                    source=str(a.data/'observation_history.csv'),checkpoint_sha256=r['checkpoint_sha256']))
    for root in a.run:
        sid='run_'+root.name;prov=load(root/'provenance.json');relations.append(dict(series_id=sid,run=str(root),
            initial_edit_sha256=prov.get('initial_edit_sha256'),observer_sha256=prov.get('observer_sha256'),initialization=prov.get('initialization'),
            relation='manifest_declared_initialization; independent step origin, no concatenation'))
        for filename in ('history.json','validation_history.json'):
            path=root/filename;inputs[str(path)]=sha(path);records=load(path)
            for r in records:
                step=int(r['training_step']);keys=('optimization_loss','pg_loss','aux_loss','d1','d2','j_bd')if filename=='history.json'else('d1','d2','j_bd')
                if filename=='validation_history.json':
                    frames=r.get('series',[])
                    if len(frames)!=4 or any(not f['series'].startswith('development/')for f in frames):raise ValueError('Not a four-frame development evaluation')
                for key in keys:
                    if key not in r:continue
                    if filename=='history.json'and 'loss'not in key:
                        if not r.get('valid')or len(r.get('stream_hashes',[]))!=9:raise ValueError('Missing nine-point physical record fingerprints')
                    kind='recorded_optimizer_loss'if 'loss'in key else 'recorded_measured_training_bd'if filename=='history.json'else'recorded_measured_validation_bd'
                    item=dict(series_id=sid,step=step,metric=('validation_'if filename=='validation_history.json'else'training_')+key,value=r[key],kind=kind,source=str(path),checkpoint_sha256='')
                    (losses if 'loss'in key else rows).append(item)
    for name,data in [('bd_metrics.csv',rows),('loss_and_auxiliary_metrics.csv',losses)]:
        with (a.output/name).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=['series_id','step','metric','value','kind','source','checkpoint_sha256']);w.writeheader();w.writerows(data)
    (a.output/'sources.json').write_text(json.dumps(dict(inputs=inputs,relations=relations,step_rule='Each run retains its own completed environment-step axis; no fictional global training counter'),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    # Avoid duplicating a pre-exported series when the same run is supplied.
    excluded={'joint_195607'if root.name=='195607'else'independent_072203'if root.name=='072203'else''for root in a.run
              if any(r['series_id']=='run_'+root.name and r['metric'].startswith('validation_')for r in rows)}
    for ax,key in zip(axes,('d1','d2','j_bd')):
        for sid in sorted(set(r['series_id']for r in rows)-excluded):
            rs=sorted([r for r in rows if r['series_id']==sid and r['metric']=='validation_'+key],key=lambda r:r['step'])
            if rs:ax.plot([r['step']for r in rs],[r['value']if r['value']is not None else np.nan for r in rs],marker='o',label=sid)
        ax.set_xlabel('Completed Training Step within each run');ax.set_ylabel(key+' (percentage points)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.output/'Validation_BD_history.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    rs=[r for r in rows if r['series_id']=='joint_195607'and r['metric']=='validation_j_bd']
    if not rs:rs=[r for r in rows if r['series_id']=='run_195607'and r['metric']=='validation_j_bd']
    ax.plot([r['step']for r in rs],[r['value']for r in rs],marker='o');ax.set_xlabel('Completed Training Step in run 195607');ax.set_ylabel('Measured BD objective (pp)');ax.set_title('Development objective detail; all measured points');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.output/'Development_objective_detail.png');plt.close(fig)
    print('Saved separate BD / loss tables and plots; no model execution')

if __name__=='__main__':main()
