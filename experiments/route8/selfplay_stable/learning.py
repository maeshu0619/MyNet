"""prefix方策勾配を維持し、Rootの関数変化をKL制約で制御する。"""
import copy
import json
from pathlib import Path
import random
import numpy as np
import torch
from experiments.route8.selfplay.learning import restore as restore_v1
from experiments.route8.selfplay.environment import reward
from .policy import choose,distribution
from .environment import native_signature


def rollout(model,env,voxel,config,greedy=False):
    env.prepare(voxel);prefix=0.;trajectory=[];audits=[];rootrow=None
    for phase in range(config.get('max_actions',3)):
        before=env.current;signature=native_signature(before)
        action,t,audit=choose(model,env,phase,config,greedy)
        row,done=env.transition(action,root=phase==0);r,info=reward(env.frame.base,row)
        if env.invalid:r=prefix-.1
        t['prefix']=prefix;trajectory.append(t)
        audit.update(reward_before=prefix,reward_after=r,reward=r,immediate_gain=r-prefix,
            outside_support=info['outside_support'],reward_details=info,
            Actual_compression_percent=100*(row['bits']/env.initial['baseline']['bits']-1),
            bits=row['bits'],main_bits=8*Path(row['actual']['streams'][0]).stat().st_size,
            side_metadata_bits=8*Path(row['actual']['streams'][1]).stat().st_size,SLNE_aux_bits=0,
            d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],
            delta_bits=row['bits']-before['bits'],delta_D1=row['d1_psnr']-before['d1_psnr'],
            delta_D2=row['d2_psnr']-before['d2_psnr'],operations=env.last_operations,invalid=env.invalid,
            unchanged_native_input=native_signature(row)==signature)
        if phase==0:rootrow=row
        audits.append(audit);prefix=r
        if done:break
    return trajectory,dict(final_reward=prefix,root_reward=audits[0]['reward_after'],actions=audits,
        root_result=rootrow,final=row,source=env.entry['source'],dataset=env.entry['dataset'],voxel=voxel)


def flat_grad(loss,params):
    g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p,x in zip(params,g)])


def mean_kl(old,new):
    values=torch.stack([(p*(p.log()-q.log())).sum() for p,q in zip(old,new)])
    return float(values.mean()),float(values.max())


class Learner:
    def __init__(self,initial,config,probes=()):
        if (config.get('lr',1e-4)<=0 or config.get('temperature',2.)<=0
            or not 0<config.get('epsilon',.1)<1 or config.get('beta',1e-4)<0):
            raise ValueError('lr/temperatureは正、epsilonは0と1の間、betaは非負')
        torch.set_num_threads(2);self.model,cp=restore_v1(initial);self.model.train()
        self.config=copy.deepcopy(config);self.probes=probes
        self.params=[p for p in self.model.parameters() if p.requires_grad]
        self.optimizer=torch.optim.Adam(self.params,lr=config.get('lr',1e-4))
        # 全対照を同じv1の重み・moment・乱数状態から開始する。
        if config.get('resume_moments',True):
            self.optimizer.load_state_dict(cp['optimizer'])
            for group in self.optimizer.param_groups:group['lr']=config.get('lr',1e-4)
        torch.manual_seed(config.get('seed',938));np.random.seed(config.get('seed',938));random.seed(config.get('seed',938))
        self.step=0;self.accepted=0
        self.anchor=self.probabilities()

    def probabilities(self):
        with torch.no_grad():
            return [distribution(self.model,x,rows,self.config)[5].detach().clone() for x,rows in self.probes]

    def update(self,runs):
        roots=[];follows=[];regularizers=[];root_regs=[];follow_regs=[];terms=[]
        for trajectory,record in runs:
            root=trajectory[0];roots.append(-(record['final_reward']-root['prefix'])*root['logp'])
            follows.append(sum((-(record['final_reward']-t['prefix'])*t['logp'] for t in trajectory[1:]),root['logp']*0))
            terms.extend(-(record['final_reward']-t['prefix'])*t['logp'] for t in trajectory)
            local_regs=[(-t['entropy'] if self.config['regularizer']=='entropy' else t['kl']) for t in trajectory]
            regularizers.extend(local_regs);root_regs.append(local_regs[0])
            follow_regs.append(sum(local_regs[1:],local_regs[0]*0))
        rloss=torch.stack(roots).mean();floss=torch.stack(follows).mean();pg=torch.stack(terms).sum()/len(runs)
        reg=self.config.get('beta',1e-4)*torch.stack(regularizers).sum()/len(runs)
        gr,gf,gp,gk=[flat_grad(x,self.params) for x in (rloss,floss,pg,reg)]
        # Rootの大きな勾配で、後続における正則化の相対的な影響を隠さない。
        gkr=flat_grad(self.config.get('beta',1e-4)*torch.stack(root_regs).mean(),self.params)
        gkf=flat_grad(self.config.get('beta',1e-4)*torch.stack(follow_regs).mean(),self.params)
        old=[p.detach().clone() for p in self.params];moments=copy.deepcopy(self.optimizer.state_dict())
        previous=self.probabilities()
        self.optimizer.zero_grad(set_to_none=True);(pg+reg).backward()
        norm=float(torch.nn.utils.clip_grad_norm_(self.params,5.,error_if_nonfinite=True));self.optimizer.step()
        proposed=[p.detach().clone() for p in self.params];alpha=1.;accepted=True;local=(0.,0.);anchor=(0.,0.)
        if self.config.get('guard'):
            accepted=False
            for attempt in range(9):
                alpha=2.**(-attempt)
                with torch.no_grad():
                    for p,a,b in zip(self.params,old,proposed):p.copy_(a+alpha*(b-a))
                current=self.probabilities();local=mean_kl(previous,current);anchor=mean_kl(self.anchor,current)
                anchor_limit=self.config.get('root_anchor_kl',.002)
                # 初期方策からの恒久的な距離制限と、一更新の制限は別々に比較する。
                anchor_ok=anchor_limit is None or (anchor[0]<=anchor_limit and anchor[1]<=self.config.get('root_anchor_max_kl',.01))
                if (local[0]<=self.config.get('root_step_kl',1e-4) and local[1]<=self.config.get('root_step_max_kl',5e-4)
                    and anchor_ok):
                    accepted=True;break
            if not accepted:
                with torch.no_grad():
                    for p,a in zip(self.params,old):p.copy_(a)
                self.optimizer.load_state_dict(moments);alpha=0.
                actual=self.probabilities();local=mean_kl(previous,actual);anchor=mean_kl(self.anchor,actual)
        else:
            # 制約なしの対照でもRoot変化を計測する。ゼロを未計測の意味で記録しない。
            actual=self.probabilities()
            if actual:local=mean_kl(previous,actual);anchor=mean_kl(self.anchor,actual)
        self.step+=1;self.accepted+=int(accepted)
        delta=torch.cat([(p.detach()-a).flatten() for p,a in zip(self.params,old)])
        cos=lambda a,b:float(torch.dot(a,b)/(a.norm()*b.norm()+1e-30))
        return dict(update=self.step,accepted_updates=self.accepted,accepted=accepted,step_fraction=alpha,
            Actor_loss=float(pg.detach()),Root_loss=float(rloss.detach()),Follow_loss=float(floss.detach()),
            Regularizer_loss=float(reg.detach()),PG_l2=float(gp.norm()),Root_l2=float(gr.norm()),Follow_l2=float(gf.norm()),
            Regularizer_l2=float(gk.norm()),PG_Regularizer_cosine=cos(gp,gk),Root_Follow_cosine=cos(gr,gf),
            Root_regularizer_l2=float(gkr.norm()),Follow_regularizer_l2=float(gkf.norm()),
            Root_PG_Regularizer_cosine=cos(gr,gkr),Follow_PG_Regularizer_cosine=cos(gf,gkf),
            gradient_l2=norm,gradient_rms=norm/np.sqrt(sum(p.numel() for p in self.params)),
            clipped=norm>5.,parameter_update_l2=float(delta.norm()),root_step_KL=local[0],root_step_max_KL=local[1],
            root_anchor_KL=anchor[0],root_anchor_max_KL=anchor[1],reward=float(np.mean([r['final_reward'] for _,r in runs])),
            root_KL_measured=bool(self.probes),
            root_reward=float(np.mean([r['root_reward'] for _,r in runs])),
            follow_gain=float(np.mean([r['final_reward']-r['root_reward'] for _,r in runs])),
            Actual_compression_percent=float(np.mean([r['actions'][-1]['Actual_compression_percent'] for _,r in runs])),
            lr=self.optimizer.param_groups[0]['lr'],config=copy.deepcopy(self.config))

    def save(self,path,protocol):
        payload=dict(schema='route8_self_stable',model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            step=self.step,accepted=self.accepted,config=self.config,protocol=protocol,anchor=self.anchor,
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        path=Path(path);temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)

    def resume(self,path):
        p=torch.load(path,map_location='cpu');self.model.load_state_dict(p['model']);self.optimizer.load_state_dict(p['optimizer'])
        self.step=p['step'];self.accepted=p['accepted'];self.config=p['config'];self.anchor=p['anchor']
        torch.set_rng_state(p['torch_rng']);np.random.set_state(p['numpy_rng']);random.setstate(p['python_rng'])


def restore(path):
    payload=torch.load(path,map_location='cpu')
    if payload['schema']=='route8_self_actual_v1':
        m,_=restore_v1(path);return m,dict(max_actions=3,temperature=2.,epsilon=.1,proposal='v1',regularizer='entropy')
    from models.route8.self_policy import SelfPolicy
    m=SelfPolicy();m.load_state_dict(payload['model']);m.root_grid='novel';m.eval()
    return m,payload['config']
