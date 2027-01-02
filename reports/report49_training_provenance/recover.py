"""Read-only inventory and metric reconstruction."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from experiments.route12.bd_objective import measured,WIDTHS

OB=Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC')
OL=Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC')
R10=Path('/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified')
EV=Path('/data/maejima/log/independent_experiments/route10_20261218')
R44=Path('/data/maejima/log/20261231/MyNet_train/195607')
R48=Path('/data/maejima/log/20270102/MyNet_train/072203')
INPUTS={}

def sha(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(p):
    p=Path(p);INPUTS[str(p)]=sha(p);return json.loads(p.read_text())

def csvread(p):
    p=Path(p);INPUTS[str(p)]=sha(p)
    with p.open()as f:return list(csv.DictReader(f))

def write(p,value):p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))

def savecsv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    inventory=[]
    for f in sorted(OB.iterdir()):
        m=re.fullmatch(r'(\d+)\.pth',f.name)
        if not m:continue
        inventory.append(dict(component='observation',file=str(f),file_index=int(m[1]),sha256=sha(f),bytes=f.stat().st_size,
            runtime_exists=f.with_name(f.name+'.actor_critic_runtime.pth').exists(),
            optimizer_state_exists=f.with_name(f.stem+'_training_state.pth').exists()))
    checkpoints={}
    for name in ('initial.pth','episode_0001.pth','episode_0002.pth'):
        f=R10/name;d=torch.load(f,map_location='cpu');step=len(d['history']);h=sha(f)
        checkpoints[step]=dict(path=str(f),sha256=h)
        inventory.append(dict(component='route10_additional',file=str(f),updates=step,sha256=h,bytes=f.stat().st_size,optimizer_state_exists='optimizer'in d))
    frozen=read(EV/'frozen_candidate/manifest.json')
    assert checkpoints[16]['sha256']==frozen['sha256']==sha(EV/'frozen_candidate/route10_000016.pth')
    for f in (R10/'protected').glob('*.pth'):
        if f.name.startswith('native_'):continue
        inventory.append(dict(component=f.stem,file=str(f),sha256=sha(f),bytes=f.stat().st_size))
    savecsv(out/'checkpoint_inventory.csv',inventory)
    log=csvread(OL/'174041_checkpoint_metrics_epi.csv');epi=csvread(OL/'174041_epi_metrics.csv')
    frame=read(OL/'174041_training_frames.json');per=int(frame['steps_per_episode']);epochs=[];success=0
    ids={r['file_index']:r for r in inventory if r['component']=='observation'}
    for r in log:
        e=int(r['episode']);success+=int(r['optimizer_step_count']);x=dict(r)
        x.update(training_step=e*per,successful_update_rounds_cumulative=success,measurement_kind='recorded_optimizer_metrics',
            source_csv=str(OL/'174041_checkpoint_metrics_epi.csv'),source_row_episode=e,
            checkpoint_file=ids[e-1]['file']if e-1 in ids else '',checkpoint_sha256=ids[e-1]['sha256']if e-1 in ids else '',
            checkpoint_association='zero_based_filename; historical saver and completed-episode counts; no signed run source manifest')
        epochs.append(x)
    savecsv(out/'observation_history.csv',epochs)
    external=Path('repkpu_model/ckpt-best.pth').resolve();origin=torch.load(external,map_location='cpu')
    zero=torch.load(OB/'0.pth',map_location='cpu');chosen=torch.load(OB/'42.pth',map_location='cpu')
    enc=[k for k in zero if k.startswith('encoder.')]
    equality=dict(zero_to_42_encoder_state_entries=len(enc),zero_to_42_encoder_equal=sum(torch.equal(zero[k],chosen[k])for k in enc),
        external_checkpoint=str(external),external_sha256=sha(external),
        external_encoder_common=len([k for k in enc if k in origin]),
        external_encoder_equal=sum(k in origin and torch.equal(chosen[k],origin[k])for k in enc),
        external_encoder_differences=[dict(name=k,stored_shape=list(chosen[k].shape),external_shape=list(origin[k].shape)if k in origin else None)for k in enc if k not in origin or not torch.equal(chosen[k],origin[k])])
    opt=torch.load(OB/'0_training_state.pth',map_location='cpu')['main_optimizer'];steps=[int(v['step'])for v in opt['state'].values()if 'step'in v]
    equality.update(earliest_optimizer_state_entries=len(steps),earliest_optimizer_step_range=[min(steps),max(steps)])
    equality['stem_equals_external_channel_mean']=torch.equal(chosen['encoder.stem.0.weight'],origin['encoder.stem.0.weight'].mean(1,keepdim=True))
    write(out/'observation_state_evidence.json',equality)
    sequences=[dict(source=s['sequence'],frames=s['frames'],first=s['files'][0],last=s['files'][-1])for s in frame['sequences']]
    write(out/'observation_summary.json',dict(checkpoints=len(ids),file_index_range=[min(ids),max(ids)],episodes=len(log),
        steps_per_episode=per,completed_environment_steps=len(log)*per,recorded_successful_update_rounds=success,
        first=epochs[0],selected_index42=epochs[42],last=epochs[-1],sequences=sequences,
        selected_encoder_state=equality,bd_history_available=False,reason='Logged compression deltas/geometry are not nine-point D1/D2 RD curves'))
    excerpts=[]
    with (OL/'174041.txt').open(errors='replace')as f:
        for n,s in enumerate(f,1):
            if n>90:break
            if any(t in s for t in ('Date of Training:','Optimization Modes:','Geometry Loss Type:','Checkpoint Selection:',
                'RepKPU encoder loaded:','PointTransformerNodeFeatures:','MoreTraining:','FixedEpisodeFrames:','ExplorationSchedule:','Profiling:')):
                excerpts.append(dict(line=n,text=s.rstrip()))
    write(out/'observation_log_evidence.json',dict(path=str(OL/'174041.txt'),sha256=sha(OL/'174041.txt'),lines=excerpts))
    savecsv(out/'route10_training.csv',[dict(r,measurement_kind='recorded_single_condition_training')for r in csvread(R10/'training.csv')])
    savecsv(out/'route10_episodes.csv',csvread(R10/'episodes.csv'))
    records={}
    for group in read(R10/'split.json').values():
        for name,r in group.items():records[name]=r;records[r['entry']['id']]=r
    protocol=read(R10/'protected/protocol.json')
    for r in protocol['train']+protocol['validation']:
        for role in ('development/','fixed/',''):records[role+r['entry']['id']]=r
    baselines={};pointrows=[];curves=[]
    def baseline(name):
        if name not in baselines:
            r=records[name];folder=Path(r['folder'])
            source=Path('/data/maejima/log/independent_experiments/route9_allseries_20261218/baselines')/name
            native_files=[source/str(q)/'baseline.json'for q in WIDTHS]
            if all(f.exists()for f in native_files):baselines[name]=[read(f)['native']for f in native_files]
            else:
                candidates=[folder/'frames'/r['entry']['id']/'baseline_curve.json',folder/'baseline_curve.json',R10/'anchors'/name/'native_curve.json']
                f=next((f for f in candidates if f.is_file()),None)
                if f is not None:baselines[name]=read(f)
                elif r.get('reuse')and Path(r['reuse']).is_file():baselines[name]=read(Path(r['reuse']))['baseline']
                else:raise FileNotFoundError('Missing saved baseline: '+name)
        return baselines[name]
    def add(series,cohort,step,frame_name,rows,source,checkpoint,kind):
        rows=sorted(rows,key=lambda r:float(r['voxel_size']));base=sorted(baseline(frame_name),key=lambda r:float(r['voxel_size']))
        r=dict(series_id=series,cohort=cohort,training_step=step,frame=frame_name,measurement_kind=kind,
            source=str(source),source_sha256=sha(source),checkpoint=checkpoint.get('path',''),checkpoint_sha256=checkpoint.get('sha256',''),valid=True,invalid_reason='')
        try:
            m=measured(base,rows);r.update({k:m[k]for k in ('d1','d2','j_bd')},pchip_d1=m['pchip'][0],pchip_d2=m['pchip'][1])
        except ValueError as e:r.update(valid=False,invalid_reason=str(e),d1=None,d2=None,j_bd=None,pchip_d1=None,pchip_d2=None)
        curves.append(r)
        for role,rr in [('baseline',base),('edited',rows)]:
            for x in rr:
                pointrows.append(dict(series_id=series,cohort=cohort,training_step=step,frame=frame_name,role=role,
                    voxel_size=x['voxel_size'],bits=x['bits'],bpp=x.get('bpp'),d1_psnr=x['d1_psnr'],d2_psnr=x['d2_psnr'],
                    native_contract=x.get('native_contract',''),quality_contract=x.get('quality_contract',''),
                    source=str(source),checkpoint_sha256=checkpoint.get('sha256',''),measurement_kind='saved_physical_rd_point'))
    legacy=[(EV/'final_initial_internal',0,'internal4'),(R10/'validation/000008',8,'internal4'),(R10/'validation/000016',16,'internal4'),
        (EV/'final_development',16,'development4'),(EV/'final_fixed',16,'fixed4')]
    for root,step,cohort in legacy:
        d=read(root/'summary.json')
        for name in d['by_series']:
            files=[root/'points'/name/str(q)/'network/result.json'for q in WIDTHS]
            if not all(p.exists()for p in files):continue
            rows=[read(p)['row']for p in files]
            add('route10_original',cohort,step,name,rows,root/'summary.json',checkpoints[step],'recalculated_from_saved_physical_rd')
    for path in sorted(R44.glob('initial_development_*.json'))+sorted(R44.glob('validation_*.json')):
        match=re.match(r'validation_(\d+)_',path.name);cycle=int(match[1])if match else 0
        d=read(path)
        if 'points'not in d:continue
        cp=R44/('curve_%06d.pth'%cycle if cycle else 'initial.pth')
        add('joint_195607','development4',cycle*9,d['summary']['series'],[x['row']for x in d['points']],path,
            dict(path=str(cp),sha256=sha(cp)if cp.exists()else ''),'recalculated_from_saved_physical_rd')
    for folder,step in [('report48_final_initial_dev4',0),('report48_final_greedy2',18)]:
        root=Path('/data/maejima/log/independent_experiments')/folder
        for path in sorted(root.glob('evaluation_*.json')):
            d=read(path);name=d['summary']['series']
            if not name.startswith('development/'):continue
            cp=R48/('curve_000002.pth'if step else 'initial.pth')
            add('independent_072203','development4',step,name,[x['row']for x in d['points']],path,
                dict(path=str(cp),sha256=sha(cp)),'recalculated_from_saved_physical_rd')
    savecsv(out/'rd_points.csv',pointrows);savecsv(out/'bd_by_frame.csv',curves)
    aggregates=[]
    keys=sorted(set((r['series_id'],r['cohort'],r['training_step'])for r in curves))
    for sid,cohort,step in keys:
        rs=[r for r in curves if (r['series_id'],r['cohort'],r['training_step'])==(sid,cohort,step)]
        valid=len(rs)==4 and all(r['valid']for r in rs)
        row=dict(series_id=sid,cohort=cohort,training_step=step,valid=valid,frames=len(rs),valid_frames=sum(r['valid']for r in rs),
            measurement_kind='mean_of_four_recalculated_frame_objectives',checkpoint_sha256=rs[0]['checkpoint_sha256'])
        for key in ('d1','d2','j_bd','pchip_d1','pchip_d2'):row[key]=float(np.mean([r[key]for r in rs]))if valid else None
        aggregates.append(row)
    savecsv(out/'bd_history.csv',aggregates)
    write(out/'recovery_summary.json',dict(checkpoint_inventory=len(inventory),observer_episodes=len(epochs),
        rd_point_records=len(pointrows),bd_frame_curves=len(curves),invalid_frame_curves=[r for r in curves if not r['valid']],
        aggregates=aggregates,new_codec_calls=0,new_training_updates=0,
        limitations=['No observer nine-point BD inferred from legacy loss/rate','Independent histories are not concatenated','Invalid/missing curves remain gaps']))
    write(out/'input_manifest.json',INPUTS)
    render(out,epochs,curves,aggregates)
    print(json.dumps(dict(inventory=len(inventory),observer_episodes=len(epochs),curves=len(curves),invalid=sum(not r['valid']for r in curves),new_actual=0),indent=2))

def render(out,epochs,curves,aggregates):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7))
    x=[int(r['training_step'])for r in epochs]
    axes[0].plot(x,[float(r['total_loss'])for r in epochs],lw=.8);axes[0].set_ylabel('Recorded optimizer loss')
    axes[1].plot(x,[float(r['full_cloud_val_actual_percent'])if r['full_cloud_val_actual_percent']else np.nan for r in epochs],lw=.8)
    axes[1].set_ylabel('Recorded rate change %, NOT BD-rate');axes[1].set_xlabel('Completed training environment steps')
    for ax in axes:ax.axvline(4300,color='gray',linestyle='--',label='file index 42 / episode 43');ax.legend()
    fig.tight_layout();fig.savefig(out/'Observation_history.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for name in sorted(set(r['frame']for r in curves if r['cohort']=='internal4')):
        rs=sorted([r for r in curves if r['cohort']=='internal4'and r['frame']==name],key=lambda r:r['training_step'])
        axes[0].plot([r['training_step']for r in rs],[r['j_bd']if r['valid']else np.nan for r in rs],marker='o',label=name)
    axes[0].set_title('Original internal frames; invalid curves stay missing');axes[0].set_xlabel('Original environment step')
    for sid in sorted(set(r['series_id']for r in aggregates if r['cohort']=='development4')):
        rs=sorted([r for r in aggregates if r['cohort']=='development4'and r['series_id']==sid],key=lambda r:r['training_step'])
        axes[1].plot([r['training_step']for r in rs],[r['j_bd']if r['valid']else np.nan for r in rs],marker='o',label=sid)
    axes[1].set_title('Same development cohort; separate runs / own origins');axes[1].set_xlabel('Training environment step within each run')
    for ax in axes:ax.set_ylabel('Recomputed measured BD objective (pp)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'BD_history.png');plt.close(fig)

if __name__=='__main__':main()
