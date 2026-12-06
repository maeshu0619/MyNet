"""共通候補表現・教師cacheとデータセット/系列単位のregistry。"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import Dataset,DataLoader
from utils.bdrate.io import save_json,sha256
from models.route7.features import action_features
from models.route8.features import context_extra,encode_extra,candidate_set,VERSION
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route8.rd import matched
from experiments.route7_distill.train import restore

R7=Path('/data/maejima/log/independent_experiments/route7_20261205_0025')

def registry(root):
    root=Path(root);path=root/'registry.json'
    if path.exists():return json.loads(path.read_text())
    records=[];seen=set();manifest=json.loads((root/'manifest.json').read_text());old=json.loads((R7/'dataset/index.json').read_text())
    for r in old['entries'] if manifest.get('reuse_route7_training',True) else []:
        if r['root'] in seen:continue
        seen.add(r['root']);case=json.loads((Path(r['root'])/'completed.json').read_text())['cases'][0]
        source=Path(case['source']);e=entry(source,'8i',source.parent.name,'train_cached' if r['split']=='train' else 'validation_8i',1023,1.)
        records.append(dict(entry=e,reuse=r['root'],folder=str(root/'frames'/e['id'])))
    for e in manifest['records']:
        records.append(dict(entry=e,reuse=None,folder=str(root/'frames'/e['id'])))
    save_json(path,records);return records

def frame_for(record):return Frame(Path(record['folder']),record['entry'],record.get('reuse'))

def prepare_cache(root,record,mode):
    root=Path(root);e=record['entry'];frame=frame_for(record);selector,_=restore(R7/'best_policy.pth');entries=[]
    try:
        frame.prepare()
        for v in e['voxels']:
            out=root/'features'/mode/e['id'];out.mkdir(parents=True,exist_ok=True);path=out/(str(v)+'.npz')
            if path.exists():
                try:
                    cached=json.loads(path.with_suffix('.json').read_text())
                    if cached['npz_sha256']!=sha256(path):raise ValueError('未完了cache')
                    entries.append(dict(npz=str(path),metadata=str(path.with_suffix('.json')),entry=e));continue
                except (FileNotFoundError,json.JSONDecodeError,ValueError):
                    from experiments.route8.recovery import archive
                    archive(path);archive(path.with_suffix('.json'))
            inp=frame.inputs(v);choices=candidate_set(inp,selector,mode);rows=frame.direct(v,choices)
            x,q=context_extra(inp,e);extra=encode_extra(x,q,choices);cost=np.full((len(rows),2),np.nan,np.float32);support=np.zeros_like(cost,bool)
            for i,r in enumerate(rows):
                for j,m in enumerate(('d1','d2')):
                    value=0. if choices[i]['kind']=='NoEdit' else matched(frame.base,r,m,'pchip')['rate_percent']
                    if value is not None:cost[i,j]=value;support[i,j]=True
            np.savez_compressed(path,context=inp['context'],actions=action_features(choices),extra=extra,cost=cost,support=support)
            meta=dict(schema=VERSION,entry=e,voxel=v,choices=choices,quality_labels_only=rows,baseline=frame.base,
                npz_sha256=sha256(path),trust='Native SR with reference main bits unless physical Actual stated',
                candidate_mode=mode,frozen_generator_checkpoint_sha256=sha256(R7/'best_policy.pth'),source_folder=record['folder'],reuse=record.get('reuse'))
            save_json(path.with_suffix('.json'),meta);entries.append(dict(npz=str(path),metadata=str(path.with_suffix('.json')),entry=e))
        return entries
    finally:frame.close()

class TeacherDataset(Dataset):
    def __init__(self,entries):self.entries=list(entries)
    def __len__(self):return len(self.entries)
    def __getitem__(self,index):
        entry=self.entries[index];meta=json.loads(Path(entry['metadata']).read_text())
        if sha256(entry['npz'])!=meta['npz_sha256']:raise ValueError('固定教師cacheが変更された')
        d=np.load(entry['npz'])
        return dict({k:torch.from_numpy(d[k]) for k in ('context','actions','extra','cost','support')},metadata=meta)

def loader(entries,batch_size=12,seed=173,balance=False):
    dataset=TeacherDataset(entries);generator=torch.Generator().manual_seed(seed)
    sampler=None
    if balance:
        counts={}
        for e in entries:counts[e['entry']['dataset']]=counts.get(e['entry']['dataset'],0)+1
        weights=[1./counts[e['entry']['dataset']] for e in entries]
        sampler=torch.utils.data.WeightedRandomSampler(weights,len(entries),replacement=True,generator=generator)
    return DataLoader(dataset,batch_size=batch_size,shuffle=sampler is None,sampler=sampler,num_workers=0,
        collate_fn=lambda items:items,generator=generator),generator

def rank_metrics(scores,rows):
    records=[]
    for s,row in zip(scores,rows):
        metric_scores=np.asarray(s)
        if metric_scores.ndim==1:metric_scores=np.repeat(metric_scores[:,None],2,axis=1)
        s=metric_scores.min(1);cost=row['cost'].numpy();valid=row['support'].numpy().all(1);choices=row['metadata']['choices']
        if not valid.any():continue
        worst=np.max(cost[valid],axis=1);ids=np.where(valid)[0];best=ids[int(worst.argmin())]
        order=np.argsort(-s,kind='stable');pred=order[0]
        local={k:bool(best in order[:k]) for k in (1,2,4,8)}
        groups={}
        for n1 in {a['n1'] for a in choices}:
            values=s[[i for i,a in enumerate(choices) if a['n1']==n1]];maximum=values.max()
            groups[n1]=float(maximum+np.log(np.exp(values-maximum).mean()))
        group_order=sorted(groups,key=lambda n:-groups[n])
        rowout=dict(dataset=row['metadata']['entry']['dataset'],sequence=row['metadata']['entry']['sequence'],
            cloud=row['metadata']['entry']['id'],voxel=row['metadata']['voxel'],
            density=row['metadata']['entry']['density'],top1=local[1],top2=local[2],top4=local[4],top8=local[8],
            regret=float(np.max(cost[pred])-worst.min()) if valid[pred] else None,
            unsupported=not bool(valid[pred]),n1_rank=group_order.index(choices[best]['n1'])+1,
            conditional_n0_rank=int(next(i for i,a in enumerate([a for a in order if choices[a]['n1']==choices[best]['n1']]) if a==best))+1)
        for j,m in enumerate(('d1','d2')):
            good=row['support'].numpy()[:,j];v=np.where(good)[0];t=v[int(cost[good,j].argmin())]
            metric_order=np.argsort(-metric_scores[:,j],kind='stable')
            rowout[m+'_best_rank']=int(np.where(metric_order==t)[0][0])+1
            corr=spearmanr(metric_scores[good,j],-cost[good,j]).correlation
            rowout[m+'_spearman']=float(corr) if np.isfinite(corr) else None
            predicted_cost=-.75*(metric_scores[:,j]-metric_scores[0,j])
            rowout[m+'_mae_percent']=float(np.mean(np.abs(predicted_cost[good]-cost[good,j])))
            rowout[m+'_sign_accuracy']=float(np.mean((predicted_cost[good]<0)==(cost[good,j]<0)))
        teacher_path=Path(row['metadata']['source_folder'])/'teacher.json'
        if teacher_path.exists():
            from experiments.native_rd_search.pilot import header
            teacher=next(r for r in json.loads(teacher_path.read_text())['mine'] if r['voxel_size']==row['metadata']['voxel'])
            baseline=next(r for r in row['metadata']['baseline'] if r['voxel_size']==row['metadata']['voxel'])
            if teacher['actual']['streams']==baseline['actual']['streams']:target=0
            else:
                counts=header(teacher['actual']['streams'][1])['counts']
                target=next((i for i,a in enumerate(choices) if[a['n0'],a['n1']]==counts),None)
            for k in (1,2,4,8):rowout['curve_teacher_top'+str(k)]=target in order[:k] if target is not None else False
            rowout['local_vs_curve_changed']=target!=best
        records.append(rowout)
    return records
