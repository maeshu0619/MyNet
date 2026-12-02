"""共有予算の条件付き比較推定と、既存Actual/CD/合法合成の再利用。"""
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
import numpy as np
import torch

from ...modules.route5_bundle_policy import BundleEditingPolicy
from ..pointcloud.route5_bundles import BundleCatalogue
from .route5_x2_runtime import FrameStore,evaluate_plan,X2Learner
from .route5_learning import gradient_stats
from utils.bdrate.io import save_json


class BundleFrameStore(FrameStore):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.catalogues={}
    def get(self,source):
        frame=super().get(source);key=frame['identity']
        if key not in self.catalogues:self.catalogues[key]=BundleCatalogue(frame['universe'])
        frame['bundle_catalogue']=self.catalogues[key]
        return frame


def evaluate_action(frame,action,encoded,codec,folder,config,decode=False,force_encode=False):
    # 評価値/合法合成/CD/stream集計は従来関数をそのまま呼び、方策だけ置き換える。
    adapter=SimpleNamespace(act_x2=lambda *args:action)
    _,record,actual=evaluate_plan(frame,adapter,encoded,codec,folder,None,0,config,False,decode)
    record['bundles']=action['bundles'];record['bundle_distributions']=action['bundle_distributions']
    record['proposal_seed']=action.get('proposal_seed')
    if force_encode and not record['operations']['realized_charge']:
        started=time.perf_counter()
        control=codec.encode(frame['grid'],Path(folder)/'identity_control',decode=False)
        if control['bits']!=frame['actual']['bits']:raise RuntimeError('同一GTのActual bitsが再現しない')
        record['identity_control_encode']=control;record['Actual_encodes']=1
        record['actual_seconds']+=time.perf_counter()-started
    save_json(Path(folder)/'bundle_measurement.json',record)
    return record,actual


def factor_losses(actions,records,baseline,config):
    """共通因子は平均cost、条件付き位置因子は独立二列の差分。"""
    common=actions[0]['score_components']
    if len(actions)==2:
        if any(actions[0][k]!=actions[1][k]for k in ('budget','Add_quota','Prune_quota')):raise ValueError('比較する予算/配分が異なる')
        for name in ('budget','composition'):
            if actions[0]['score_components'][name]is not actions[1]['score_components'][name]:raise ValueError('共有allocationのscoreでない')
        location=common['selection']-actions[1]['score_components']['selection']
    else:location=common['selection']
    result={}
    for label,key,weight,b in [('rate','rate_percent',config['w_rate'],baseline[0]),('CD','CD',config['w_cd'],baseline[1])]:
        average=float(np.mean([r[key]for r in records]));shared=weight*(average-b)
        difference=weight*(records[0][key]-records[1][key])/2 if len(actions)==2 else shared
        result[label]=dict(budget=shared*common['budget'],composition=shared*common['composition'],selection=difference*location)
    return result


class BundleLearner(X2Learner):
    def update(self,actions,records,frame_key,diagnose=False):
        before=self.baselines.get(frame_key,(0.,0.));factors=factor_losses(actions,records,before,self.config)
        if any(a['budget']>=1024 for a in actions)and not getattr(self,'large_diagnosed',False):
            diagnose=True;self.large_diagnosed=True
        params=list(self.model.named_parameters());tensors=[p for _,p in params];old={n:p.detach().clone()for n,p in params}
        metrics={};component_vectors={};loss_gradients={}
        if diagnose:
            for part in ('budget','composition','selection'):
                loss=sum(factors[label][part]for label in factors)
                grad=torch.autograd.grad(loss,tensors,retain_graph=True,allow_unused=True)
                grad=[torch.zeros_like(p)if g is None else g for p,g in zip(tensors,grad)]
                component_vectors[part]=torch.cat([g.detach().flatten()for g in grad]).numpy()
                metrics[part]={role:gradient_stats([g for (name,p),g in zip(params,grad)if name.startswith(role+'.')])for role in ('encoder','policy')}
            for label in ('rate','CD'):
                derivative=torch.autograd.grad(sum(factors[label].values()),tensors,retain_graph=True,allow_unused=True)
                derivative=[torch.zeros_like(p)if g is None else g for p,g in zip(tensors,derivative)]
                loss_gradients[label]={role:gradient_stats([g for (name,p),g in zip(params,derivative)if name.startswith(role+'.')])for role in ('encoder','policy')}
        loss=sum(value for by_part in factors.values()for value in by_part.values())
        grad=torch.autograd.grad(loss,tensors,allow_unused=True);self.optimizer.zero_grad(set_to_none=True)
        for (name,p),g in zip(params,grad):
            if g is None or not torch.isfinite(g).all():raise RuntimeError('勾配切断/非有限: '+name)
            p.grad=g
        raw=torch.cat([p.grad.detach().flatten()for p in tensors]);roles={}
        for role in ('encoder','policy'):roles[role]=dict(before_clip=gradient_stats([p.grad for n,p in params if n.startswith(role+'.')]))
        norm=float(torch.nn.utils.clip_grad_norm_(tensors,self.config['clip'],error_if_nonfinite=True));self.optimizer.step();self.step+=1
        # torch.clip_grad_norm_と同じepsilonで、診断用の成分別clip後L2を算出する。
        scale=min(1.,self.config['clip']/(norm+1e-6))
        for part,by_role in metrics.items():
            for role,m in by_role.items():m['after_joint_clip_l2']=m['l2']*scale
        for role,m in roles.items():
            subset=[(n,p)for n,p in params if n.startswith(role+'.')]
            m['after_clip']=gradient_stats([p.grad for n,p in subset]);m['update']=gradient_stats([p.detach()-old[n]for n,p in subset])
            m['relative_update']=m['update']['l2']/max(gradient_stats([old[n]for n,p in subset])['l2'],1e-12)
        self.baselines[frame_key]=tuple(.9*b+.1*float(np.mean([r[key]for r in records]))for b,key in zip(before,('rate_percent','CD')))
        statistics=dict(raw_L2=norm,clipped=norm>self.config['clip'],roles=roles,factor_gradients=metrics,loss_gradients=loss_gradients,
            cost_mean=float(np.mean([self.config['w_rate']*r['rate_percent']+self.config['w_cd']*r['CD']for r in records])))
        return statistics,raw.cpu().numpy()


def save_checkpoint(path,model,learner,generator,config,split):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema='route5_bundles_v1',model=model.state_dict(),optimizer=learner.optimizer.state_dict(),step=learner.step,
        baselines=learner.baselines,generator=generator.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
        config=config,split=split),path)


def load_checkpoint(path,model,learner=None,generator=None):
    d=torch.load(path,map_location='cpu')
    if d['schema']!='route5_bundles_v1':raise ValueError('Bundle方式のcheckpointでない')
    model.load_state_dict(d['model'],strict=True)
    if learner is not None:
        learner.optimizer.load_state_dict(d['optimizer']);learner.step=d['step'];learner.baselines=d['baselines']
        generator.set_state(d['generator']);torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
    return d
