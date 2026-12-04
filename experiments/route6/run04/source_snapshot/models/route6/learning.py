"""Actual Rate・実復号品質のscore-function微調整。新Criticなし。"""
import math
import random
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator


def objective(bits, base_bits, decoded, baseline, slopes, edited_penalty=0., geometry_weight=.5):
    rate = math.log(bits/base_bits)
    # q差を毎Step算出する代わりにMSE比を使う。sは訓練GTのRD局所傾き。
    quality = np.mean([10.*slopes[m]*math.log(decoded[m+'_mse']/baseline[m+'_mse']) for m in ('d1','d2')])
    return dict(Actual_C=100.*(bits/base_bits-1.), rate_term=rate, decoded_quality_term=float(quality),
                edit_geometry_term=geometry_weight*edited_penalty, total=rate+quality+geometry_weight*edited_penalty,
                interpretation='training-GT local RD tangent, not BD-rate; no quality extrapolation')


def rd_slopes(rows):
    output={}
    for m in ('d1','d2'):
        ordered=sorted(rows,key=lambda r:r[m+'_psnr']);q=np.array([r[m+'_psnr']for r in ordered]);b=np.array([r['bits']for r in ordered])
        if len(rows)<4 or np.any(np.diff(q)<=0)or np.any(np.diff(b)<=0):
            raise ValueError('訓練GTのRD曲線が非単調/不足。点除外・外挿しない')
        f=PchipInterpolator(q,np.log10(b),extrapolate=False)
        output[m]={r['voxel_size']:float(f.derivative()(r[m+'_psnr']))for r in rows}
    return output


def stats(values):
    flat=torch.cat([v.detach().reshape(-1).float().cpu()for v in values])if values else torch.zeros(1)
    return dict(l2=float(flat.norm()),rms=float(flat.square().mean().sqrt()),count=flat.numel())


class Learner:
    def __init__(self,model,named,lr=1e-5,clip=2.):
        self.model=model;self.named=named;self.clip=clip;self.optimizer=torch.optim.Adam([p for _,p in named],lr=lr)
        self.baselines={};self.step=0

    def update(self,debug,cost,key,diagnose=True):
        lp=debug['_joint_policy_log_prob']
        if not lp.requires_grad:raise RuntimeError('Actual方策のlog probabilityが切断されている')
        before_baseline=self.baselines.get(key,0.)
        loss=(float(cost['total'])-before_baseline)*lp
        parts={}
        if diagnose:
            for name in ('rate_term','decoded_quality_term','edit_geometry_term'):
                g=torch.autograd.grad(float(cost[name])*lp,[p for _,p in self.named],retain_graph=True,allow_unused=True)
                parts[name]=stats([v for v in g if v is not None])
        old=[p.detach().clone()for _,p in self.named];self.optimizer.zero_grad(set_to_none=True);loss.backward()
        raw=stats([p.grad for _,p in self.named if p.grad is not None]);roles={}
        for role,token in [('Where','candidate'),('Amount','amount'),('Condition','route6_')]:
            roles[role]=stats([p.grad for n,p in self.named if token in n and p.grad is not None])
        if hasattr(self.model,'actuator'):
            from .sampling import clip_joint_gradients
            if any(not torch.isfinite(p.grad).all()for _,p in self.named if p.grad is not None):
                raise RuntimeError('非有限勾配')
            clip_report=clip_joint_gradients(self.model,self.clip)
            norm=raw['l2']
        else:
            norm=float(torch.nn.utils.clip_grad_norm_([p for _,p in self.named],self.clip,error_if_nonfinite=True))
            clip_report={}
        clipped=stats([p.grad for _,p in self.named if p.grad is not None]);self.optimizer.step();self.step+=1
        update=stats([p.detach()-v for (_,p),v in zip(self.named,old)])
        self.baselines[key]=.9*before_baseline+.1*float(cost['total'])
        return dict(gradient_raw=raw,gradient_clipped=clipped,clipped=clipped['l2']<raw['l2']-1e-8,clip_roles=clip_report,gradient_roles=roles,
                    component_gradients=parts,update=update,update_relative=update['l2']/max(stats(old)['l2'],1e-12),
                    log_probability=float(lp.detach()),baseline_before=before_baseline,
                    baseline_role='same frame/condition previous EMA; no current action dependence')

    def save(self,path,config,split):
        path=Path(path)
        if path.exists():raise FileExistsError(path)
        torch.save(dict(schema='route6_v1',model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
                        step=self.step,baselines=self.baselines,optimizer_parameter_names=[n for n,_ in self.named],torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all()if any(p.is_cuda for _,p in self.named)else [],
                        numpy_rng=np.random.get_state(),python_rng=random.getstate(),config=config,split=split),path)

    def resume(self,path):
        d=torch.load(path,map_location='cpu')
        if d.get('schema')!='route6_v1':raise ValueError('Route6の保存再開形式でない')
        if d.get('optimizer_parameter_names') != [n for n,_ in self.named]:
            raise ValueError('微調整対象が異なる旧optimizer。--checkpointで重みだけ移行すること')
        self.model.load_state_dict(d['model'],strict=True);self.optimizer.load_state_dict(d['optimizer'])
        self.step=d['step'];self.baselines=d['baselines'];torch.set_rng_state(d['torch_rng'])
        np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
        if d['cuda_rng']:torch.cuda.set_rng_state_all(d['cuda_rng'])
