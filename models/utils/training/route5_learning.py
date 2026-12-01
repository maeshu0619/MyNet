"""Two-term Actual score-function learning; no Critic or surrogate gradients."""
import math
import random
import numpy as np
import torch


def gradient_stats(tensors):
    values=[x for x in tensors if x is not None];n=sum(x.numel()for x in values)
    square=sum(float(x.detach().double().square().sum())for x in values)
    return dict(l2=math.sqrt(square),rms=math.sqrt(square/max(n,1)),elements=n)


class ActualCDLearner:
    def __init__(self,model,lr=1e-4,w_rate=3.,w_cd=150.,clip=1.):
        if lr<=0 or w_rate<=0 or w_cd<=0 or clip<=0:raise ValueError('Learning settings must be positive')
        self.model=model;self.optimizer=torch.optim.Adam(model.parameters(),lr=lr)
        self.w_rate=w_rate;self.w_cd=w_cd;self.clip=clip;self.baselines={};self.step=0

    def update(self,log_probability,rate,cd,frame):
        if not math.isfinite(rate)or not math.isfinite(cd)or cd<0:raise ValueError('Invalid Actual/CD teacher')
        before=self.baselines.get(frame,(0.,0.))  # State-only, read BEFORE current action.
        ar=self.w_rate*(rate-before[0]);ag=self.w_cd*(cd-before[1]);adv=ar+ag
        params=list(self.model.named_parameters());old={k:p.detach().clone()for k,p in params}
        # One reverse pass. This is exactly d[(ar+ag)*log_pi]/d(theta),
        # not a replacement of pathwise compression/geometry gradients.
        score=torch.autograd.grad(log_probability,[p for _,p in params],allow_unused=True)
        self.optimizer.zero_grad(set_to_none=True)
        for (name,p),g in zip(params,score):
            if g is None or not torch.isfinite(g).all():raise RuntimeError('Disconnected/nonfinite score gradient: '+name)
            p.grad=g*adv
        metrics={}
        for role in ('encoder','policy'):
            rows=[i for i,(name,p)in enumerate(params)if name.startswith(role+'.')]
            metrics[role]=dict(score=gradient_stats([score[i]for i in rows]),
                rate=gradient_stats([score[i]*ar for i in rows]),CD=gradient_stats([score[i]*ag for i in rows]),
                before_clip=gradient_stats([params[i][1].grad for i in rows]),
                rate_CD_cosine=float(np.sign(ar*ag))if ar and ag else None)
        norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.clip,error_if_nonfinite=True))
        for role in metrics:
            metrics[role]['after_clip']=gradient_stats([p.grad for name,p in params if name.startswith(role+'.')])
        self.optimizer.step();self.step+=1
        for role in metrics:
            rows=[(name,p)for name,p in params if name.startswith(role+'.')]
            delta=gradient_stats([p.detach()-old[name]for name,p in rows]);initial=gradient_stats([old[name]for name,p in rows])
            metrics[role]['update_L2']=delta['l2'];metrics[role]['relative_update']=delta['l2']/max(initial['l2'],1e-12)
        self.baselines[frame]=(.9*before[0]+.1*rate,.9*before[1]+.1*cd)
        return dict(objective=self.w_rate*rate+self.w_cd*cd,policy_loss=adv*float(log_probability.detach()),
            rate_advantage=ar,CD_advantage=ag,baseline_before=before,gradient_pre_clip_L2=norm,clipped=norm>self.clip,gradients=metrics)


def save_checkpoint(path,model,learner,generator,config,cache):
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema='route5_phase2_v1',model=model.state_dict(),optimizer=learner.optimizer.state_dict(),
        step=learner.step,baselines=learner.baselines,generator=generator.get_state(),
        torch_rng=torch.random.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[],config=config,observation_cache=cache,
        codec_sha256=config.get('codec_sha256')),path)


def restore_checkpoint(path,model,learner=None,generator=None):
    data=torch.load(path,map_location='cpu')
    if data.get('schema')not in ('route5_phase2_v1','route5_phase2_inference_v1'):raise ValueError('Not a Route5 Phase2 checkpoint')
    model.load_state_dict(data['model'],strict=True)
    if learner is not None:
        if data.get('schema')!='route5_phase2_v1':raise ValueError('Inference export cannot resume training')
        learner.optimizer.load_state_dict(data['optimizer']);learner.step=data['step'];learner.baselines=data['baselines']
        generator.set_state(data['generator']);torch.random.set_rng_state(data['torch_rng'])
        np.random.set_state(data['numpy_rng']);random.setstate(data['python_rng'])
        if data['cuda_rng']and torch.cuda.is_available():torch.cuda.set_rng_state_all(data['cuda_rng'])
    return data
