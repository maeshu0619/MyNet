"""X2新経路の固定観測、Actual評価、2項のscore-function更新。"""
from collections import OrderedDict
import hashlib
import json
import random
from pathlib import Path
import time

import numpy as np
import torch

from ...modules.route5_x2_policy import X2EditingPolicy
from ..pointcloud.route5_x2_actions import prepare_universe,synthesize
from ..pointcloud.hierarchical_occupancy import build_hierarchy,compare_hierarchies
from .route5_training import frame_observation
from .route5_learning import gradient_stats
from utils.bdrate.io import save_json,write_geometry,sha256


class FrameStore:
    def __init__(self,root,model,codec,reuse_roots=()):
        self.root=Path(root);self.root.mkdir();(self.root/'observations').mkdir();self.model=model;self.codec=codec;self.known={};self.cache=OrderedDict();self.disk={}
        self.reuse_roots=[Path(p)for p in reuse_roots]
    def get(self,source):
        key=str(Path(source).resolve())
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        # 入力のパスから名前を特定し、再開時も既存の固定観測だけ読み取り再利用する。
        stem=hashlib.sha256(key.encode()).hexdigest()+'.pth'
        if key not in self.disk:
            for root in self.reuse_roots:
                if(root/stem).is_file():self.disk[key]=str(root/stem);break
        if key in self.disk:
            frame=torch.load(self.disk[key],map_location='cpu')
            identity=hashlib.sha256(json.dumps(dict(source=sha256(source),codec=self.codec.fingerprint,device=self.codec.settings['codec_device']),sort_keys=True).encode()).hexdigest()
            if frame['identity']!=identity:raise ValueError('固定観測の入力/重み/実行deviceが不一致')
            meta=json.loads((Path(frame['grid']).parent/'frame.json').read_text())
            if any(sha256(s)!=h for s,h in meta['stream_sha256'].items()):raise ValueError('再利用streamが変化')
        else:
            frame=frame_observation(source,self.model,self.codec,self.root/'observations',self.known)
            frame['universe']=prepare_universe(frame['observation'].hierarchy,frame['native_context'])
            path=self.root/(hashlib.sha256(key.encode()).hexdigest()+'.pth');torch.save(frame,path);self.disk[key]=str(path)
        self.cache[key]=frame
        while len(self.cache)>2:self.cache.popitem(last=False)
        return frame


def evaluate_plan(frame,model,encoded,codec,folder,generator,seed,config,greedy=False,decode=False,context=False):
    folder=Path(folder);folder.mkdir();start=time.perf_counter()
    action=model.act_x2(encoded,frame['universe'],generator,seed,config['max_ratio'],greedy)
    edited,op=synthesize(frame['universe'],action['events'],action['selected'],action['budget'])
    points=np.unique(edited.numpy(),axis=0);mine=folder/'MINE.ply';write_geometry(mine,points)
    geometry=frame['reference'].measure(points,workers=2)
    t=time.perf_counter();actual=frame['actual']if not op['realized_charge']else codec.encode(mine,folder/'codec',context=context,decode=decode)
    actual_seconds=time.perf_counter()-t
    after=build_hierarchy(torch.tensor(points),4,neighbors=False);delta=compare_hierarchies(frame['observation'].hierarchy,after)
    rate=100.*(actual['bits']/frame['actual']['bits']-1.)
    record=dict(source=frame['source'],GT_bits=frame['actual']['bits'],MINE_bits=actual['bits'],rate_percent=rate,CD=geometry['chamfer'],
        objective=config['w_rate']*rate+config['w_cd']*geometry['chamfer'],operations=op,
        requested_budget=action['budget'],Add_quota=action['Add_quota'],Prune_quota=action['Prune_quota'],
        Keep_probability=action['budget_probabilities'][0],budget_choices=action['budget_choices'],budget_probabilities=action['budget_probabilities'],
        composition_choices=action.get('composition_choices',[]),composition_probabilities=action.get('composition_probabilities',[]),
        exhausted=action['exhausted'],decisions=action['decisions'],log_probability=float(action['log_probability'].detach()),
        before_counts=frame['observation'].hierarchy.counts.tolist(),after_counts=after.counts.tolist(),
        hierarchy_delta=[dict(added=len(x['added']),removed=len(x['removed']),mask_changes=int(x['changed_child_mask'].sum()))for x in delta['levels']],
        actual_seconds=actual_seconds,plan_seconds=time.perf_counter()-start,Actual_encodes=int(op['realized_charge']>0),
        Native_CUDA_peak_MiB=actual.get('CUDA_peak_torch_allocated_MiB'),MINE_input_sha256=sha256(mine))
    save_json(folder/'measurement.json',record)
    if not decode:mine.unlink()  # 生成した一時PLYのみ削除。操作座標・stream・hashは保持する。
    return action,record,actual


class X2Learner:
    def __init__(self,model,config):
        self.model=model;self.config=config;self.optimizer=torch.optim.Adam(model.parameters(),lr=config['lr']);self.baselines={};self.step=0
    def update(self,actions,records,frame_key):
        wr=self.config['w_rate'];wg=self.config['w_cd'];before=self.baselines.get(frame_key,(0.,0.))
        if len(actions)==2:
            score=actions[0]['log_probability']-actions[1]['log_probability']
            ar=wr*(records[0]['rate_percent']-records[1]['rate_percent'])/2
            ag=wg*(records[0]['CD']-records[1]['CD'])/2
        else:
            score=actions[0]['log_probability'];ar=wr*(records[0]['rate_percent']-before[0]);ag=wg*(records[0]['CD']-before[1])
        params=list(self.model.named_parameters());old={k:p.detach().clone()for k,p in params}
        g=torch.autograd.grad(score,[p for _,p in params],allow_unused=True);self.optimizer.zero_grad(set_to_none=True)
        for (name,p),v in zip(params,g):
            if v is None or not torch.isfinite(v).all():raise RuntimeError('勾配切断/非有限: '+name)
            p.grad=v*(ar+ag)
        raw=torch.cat([p.grad.detach().flatten()for _,p in params]);metrics={}
        for role in ('encoder','policy'):
            ids=[i for i,(name,p)in enumerate(params)if name.startswith(role+'.')]
            metrics[role]=dict(rate=gradient_stats([g[i]*ar for i in ids]),CD=gradient_stats([g[i]*ag for i in ids]),
                before_clip=gradient_stats([params[i][1].grad for i in ids]))
        norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.config['clip'],error_if_nonfinite=True))
        self.optimizer.step();self.step+=1
        for role,m in metrics.items():
            rows=[(name,p)for name,p in params if name.startswith(role+'.')]
            m['after_clip']=gradient_stats([p.grad for name,p in rows]);m['update']=gradient_stats([p.detach()-old[name]for name,p in rows])
            m['relative_update']=m['update']['l2']/max(gradient_stats([old[name]for name,p in rows])['l2'],1e-12)
        r=float(np.mean([x['rate_percent']for x in records]));c=float(np.mean([x['CD']for x in records]))
        self.baselines[frame_key]=(.9*before[0]+.1*r,.9*before[1]+.1*c)
        return dict(rate_signal=ar,CD_signal=ag,raw_L2=norm,clipped=norm>self.config['clip'],gradients=metrics),raw.cpu().numpy()


def save_state(path,model,learner,generator,config,split):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema='route5_x2_v1',model=model.state_dict(),optimizer=learner.optimizer.state_dict(),
        step=learner.step,baselines=learner.baselines,generator=generator.get_state(),torch_rng=torch.random.get_rng_state(),
        numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[],config=config,split=split),path)


def load_state(path,model,learner=None,generator=None):
    d=torch.load(path,map_location='cpu')
    if d.get('schema')!='route5_x2_v1':raise ValueError('X2新設計のcheckpointではない')
    model.load_state_dict(d['model'],strict=True)
    if learner is not None:
        learner.optimizer.load_state_dict(d['optimizer']);learner.step=d['step'];learner.baselines=d['baselines']
        generator.set_state(d['generator']);torch.random.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng'])
        random.setstate(d['python_rng'])
        if d['cuda_rng']:torch.cuda.set_rng_state_all(d['cuda_rng'])
    return d
