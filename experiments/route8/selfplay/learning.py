"""短いon-policy軌跡と、編集前Actual報酬を引く正しいscore-function推定。"""
import copy,json,time,random
from pathlib import Path
import numpy as np
import torch
from models.route8.self_policy import SelfPolicy,StateBaseline
from experiments.route8.selfplay.actions import roots,proposals,features,FAMILIES
from experiments.route8.selfplay.environment import reward

def choose(model,inp,entry,rows,points=None,native=None,greedy=False):
    f=features(inp,entry,rows,points,native)
    scores,labels,groups,family,mix=model.distribution(*f,[a['family'] for a in rows])
    k=int(family.probs.argmax()) if greedy else int(family.sample())
    conditional=mix(scores[groups[k]])
    j=int(conditional.probs.argmax()) if greedy else int(conditional.sample());i=int(groups[k][j])
    lp=family.log_prob(torch.tensor(k))+conditional.log_prob(torch.tensor(j))
    entropy=family.entropy()+sum(family.probs[t]*mix(scores[g]).entropy() for t,g in enumerate(groups))
    state=((f[0]-model.count.mean)/model.count.scale.clamp_min(.05)).clamp(-6,6).detach()
    audit=dict(action=rows[i],index=i,family_prob={k:float(p.detach()) for k,p in zip(labels,family.probs)},
        log_probability=float(lp.detach()),probability=float(lp.detach().exp()),entropy=float(entropy.detach()),
        candidates=len(rows),quality_values_input=False)
    return rows[i],lp,entropy,state,audit

def rollout(model,env,v,max_actions=2,greedy=False,structural=True):
    env.prepare(v);trajectory=[];audits=[];start=time.perf_counter();prefix=0.
    for t in range(max_actions):
        rows=roots(env.inp,getattr(model,'root_grid','novel')) if t==0 else proposals(env.points,env.inp,env.native)
        if not structural and t>0:rows=[r for r in rows if r['family'] in ('Stop','Count')]
        a,lp,entropy,state,audit=choose(model,env.inp,env.entry,rows,None if t==0 else env.points,env.native,greedy)
        row,done=env.transition(a,root=t==0)
        r,info=reward(env.frame.base,row)
        if env.invalid:r=prefix-.1;info=dict(info,invalid_realization_penalty=.1)
        trajectory.append(dict(logp=lp,entropy=entropy,state=state,prefix=prefix))
        audit.update(step=t,reward_before=prefix,reward_after=r,reward=info,
            Actual_compression_percent=100*(row['bits']/env.initial['baseline']['bits']-1),bits=row['bits'],
            d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],operations=getattr(env,'last_operations',{}),invalid=env.invalid)
        audits.append(audit);prefix=r
        if done:break
    return trajectory,dict(final_reward=prefix,actions=audits,seconds=time.perf_counter()-start,
        source=env.entry['source'],dataset=env.entry['dataset'],voxel=v,final=row)

class Learner:
    def __init__(self,initial,mode='prefix',lr=1e-4,seed=831):
        torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        self.model=SelfPolicy();self.model.initialize(initial);self.mode=mode;self.step=0
        self.critic=StateBaseline();self.optimizer=torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad],lr=lr)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=3e-4)
    def update(self,rollouts):
        actor=[];critic=[];entropies=[];advantages=[]
        for trajectory,record in rollouts:
            for t in trajectory:
                # R(prefix)は現行動の選択前の実測値。将来の最終報酬を先読みしたbaselineではない。
                target=t['state'].new_tensor(record['final_reward']-t['prefix'])
                prediction=self.critic(t['state'])
                advantage=target-(prediction.detach() if self.mode=='critic' else 0.)
                actor.append(-advantage*t['logp']);critic.append((prediction-target).square());entropies.append(t['entropy'])
                advantages.append(float(advantage.detach()))
        # 軌跡内の選択数で任意に勾配を縮小しない。独立Plan間だけ平均する。
        aloss=torch.stack(actor).sum()/len(rollouts)-1e-4*torch.stack(entropies).sum()/len(rollouts)
        closs=torch.stack(critic).mean()
        old={n:p.detach().clone() for n,p in self.model.named_parameters()}
        self.optimizer.zero_grad(set_to_none=True);aloss.backward()
        parts={}
        for token in ('scorer','condition','structure'):
            gs=[p.grad.flatten() for n,p in self.model.named_parameters() if token in n and p.grad is not None]
            parts[token]=float(torch.cat(gs).norm()) if gs else 0.
        raw=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.,error_if_nonfinite=True));self.optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.mode=='critic':closs.backward();torch.nn.utils.clip_grad_norm_(self.critic.parameters(),5.,error_if_nonfinite=True);self.critic_optimizer.step()
        self.step+=1
        update=float(torch.cat([(p.detach()-old[n]).flatten() for n,p in self.model.named_parameters()]).norm())
        return dict(update=self.step,Actor_loss=float(aloss.detach()),Critic_loss=float(closs.detach()) if self.mode=='critic' else None,
            gradient_l2=raw,gradient_rms=raw/np.sqrt(sum(p.numel() for p in self.model.parameters() if p.requires_grad)),
            clipped=raw>5.,clipped_l2=min(raw,5.),parameter_update_l2=update,gradient_parts=parts,
            entropy=float(torch.stack(entropies).mean().detach()),advantage_variance=float(np.var(advantages)),
            reward=float(np.mean([r['final_reward'] for _,r in rollouts])),
            Actual_compression_percent=float(np.mean([r['actions'][-1]['Actual_compression_percent'] for _,r in rollouts])),
            d1_psnr=float(np.mean([r['actions'][-1]['d1_psnr'] for _,r in rollouts])),d2_psnr=float(np.mean([r['actions'][-1]['d2_psnr'] for _,r in rollouts])))
    def save(self,path,config):
        d=dict(schema='route8_self_actual_v1',model=self.model.state_dict(),critic=self.critic.state_dict(),
            optimizer=self.optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),mode=self.mode,step=self.step,
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),config=config)
        path=Path(path);temporary=path.with_suffix('.tmp');torch.save(d,temporary);temporary.replace(path)
    def resume(self,path):
        d=torch.load(path,map_location='cpu');self.model.load_state_dict(d['model']);self.critic.load_state_dict(d['critic'])
        self.optimizer.load_state_dict(d['optimizer']);self.critic_optimizer.load_state_dict(d['critic_optimizer']);self.step=d['step'];self.mode=d['mode']
        self.model.root_grid=d['config'].get('root_grid','novel')
        torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng']);return d

def restore(path):
    d=torch.load(path,map_location='cpu')
    if d['schema']!='route8_self_actual_v1':raise ValueError('自己探索checkpointではない')
    model=SelfPolicy();model.load_state_dict(d['model']);model.root_grid=d['config'].get('root_grid','novel');model.eval();return model,d
