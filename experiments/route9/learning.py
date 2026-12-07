"""Actual Codecは定数として扱い、現在方策の選択列へscore-function勾配を返す。"""
import copy
import random
import time
import numpy as np
import torch
from models.route9.policy import EditingPolicy
from experiments.route8.selfplay.environment import reward
from .sampling import choose,root_distribution
from .curriculum import Curriculum


class StateBaseline:
    def __init__(self):self.values={}
    def key(self,env,phase):
        i=env.inp;b=env.initial
        return str((env.entry['dataset'],round(np.log2(env.v/env.entry['nearest_median']),1),phase,
            round(i['n0']/b['n0'],1),round(i['n1']/b['n1'],1)))
    def predict(self,key):
        count,value=self.values.get(key,(0,0.));return value if count>=4 else 0.
    def update(self,key,value):
        n,old=self.values.get(key,(0,0.));self.values[key]=(n+1,value if not n else .9*old+.1*value)


def action_rollout(model,env,voxel,config,settings,baseline=None,greedy=False,prepared=False):
    if not prepared:env.prepare(voxel)
    prefix=0.;used=0;trajectory=[];audits=[];root=None;root_probe=None
    for phase in range(config['max_decisions']):
        before=env.current;key=baseline.key(env,phase) if baseline else '';b=baseline.predict(key) if baseline else 0.
        if phase==0:root_probe=(env.inp,env.entry,copy.deepcopy(settings))
        action,t,a=choose(model,env,phase,config,settings,max(config['structural_budget']-used,0),greedy)
        started=time.perf_counter();row,done=env.transition(action,root=phase==0)
        r,info=reward(env.frame.base,row)
        if env.invalid:r=prefix-.1
        ops=env.last_operations
        if action['family'] in ('Add','Prune','Swap','FineAdd','FinePrune'):used+=ops.get('Add',0)+ops.get('Prune',0)
        if used>config['structural_budget']:raise RuntimeError('実X0構造編集予算を超過')
        t.update(prefix=prefix,baseline=b,baseline_key=key,phase=phase);trajectory.append(t)
        a.update(phase=phase,reward=r,prefix=prefix,gain=r-prefix,invalid=env.invalid,outside_support=info['outside_support'],
            reward_details=info,log_probability=float(t['logp'].detach()),log_probability_kind='joint internal decision path; not final-plan marginal',
            bits=row['bits'],delta_bits=row['bits']-before['bits'],d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],
            delta_D1=row['d1_psnr']-before['d1_psnr'],delta_D2=row['d2_psnr']-before['d2_psnr'],
            Actual_compression_percent=100*(row['bits']/env.initial['baseline']['bits']-1),operations=ops,
            structural_used=used,SR_count_operations_separately_charged=action['family']=='Count',
            codec_seconds=time.perf_counter()-started)
        audits.append(a);prefix=r
        if phase==0:root=row
        yield dict(token=t,audit=a,finished=done or phase+1==config['max_decisions'])
        if done:break
    return trajectory,dict(final_reward=prefix,root_reward=audits[0]['reward'],root_result=root,final=row,
        actions=audits,source=env.entry['source'],dataset=env.entry['dataset'],voxel=voxel),root_probe


def rollout(model,env,voxel,config,settings,baseline=None,greedy=False):
    # 旧呼出しは従来どおり完成軌跡を返す。新driverだけが一行動ずつ進める。
    stream=action_rollout(model,env,voxel,config,settings,baseline,greedy)
    while True:
        try:next(stream)
        except StopIteration as done:return done.value


def gradient(loss,params):
    g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p,x in zip(params,g)])


class Learner:
    def __init__(self,checkpoint,config):
        torch.set_num_threads(2);self.model=EditingPolicy();self.model.initialize(checkpoint);self.model.train()
        self.config=config;self.params=[p for p in self.model.parameters() if p.requires_grad]
        self.optimizer=torch.optim.Adam(self.params,lr=config['lr'])
        self.baseline=StateBaseline();self.curriculum=Curriculum(config);self.step=0
        torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    def update(self,run):
        trajectory,record,probe=run;parts={};actor=trajectory[0]['logp']*0
        for t in trajectory:
            advantage=record['final_reward']-t['prefix']-t['baseline']
            actor=actor-advantage*t['logp']
            for name,lp in t['parts'].items():parts[name]=parts.get(name,lp*0)-advantage*lp
        regularizer=self.config['beta']*sum(t['regularizer'] for t in trajectory)
        g=gradient(actor,self.params);gr=gradient(regularizer,self.params)
        part_vectors={name:gradient(loss,self.params) for name,loss in parts.items()}
        per_part={name:float(v.norm()) for name,v in part_vectors.items()}
        root_g=part_vectors.get('Root',torch.zeros_like(g));follow_g=g-root_g
        root_follow_cosine=float(torch.dot(root_g,follow_g)/(root_g.norm()*follow_g.norm()+1e-30))
        initial=[p.detach().clone() for p in self.params];previous_opt=copy.deepcopy(self.optimizer.state_dict())
        with torch.no_grad():previous=root_distribution(self.model,*probe)[5]
        self.optimizer.zero_grad(set_to_none=True);(actor+regularizer).backward()
        projection_norm=float(self.model.decision.weight.grad.norm()) if self.model.decision.weight.grad is not None else 0.
        norm=float(torch.nn.utils.clip_grad_norm_(self.params,self.config['clip'],error_if_nonfinite=True))
        clipped_norm=float(torch.cat([p.grad.reshape(-1) for p in self.params if p.grad is not None]).norm())
        self.optimizer.step()
        proposed=[p.detach().clone() for p in self.params];alpha=1.;root_kl=0.;accepted=True
        if self.config['root_step_kl']:
            accepted=False
            for attempt in range(12):
                alpha=2.**(-attempt)
                with torch.no_grad():
                    for p,a,b in zip(self.params,initial,proposed):p.copy_(a+alpha*(b-a))
                    current=root_distribution(self.model,*probe)[5]
                    root_kl=float((previous*(previous.log()-current.log())).sum())
                if root_kl<=self.config['root_step_kl']:accepted=True;break
            if not accepted:
                with torch.no_grad():
                    for p,a in zip(self.params,initial):p.copy_(a)
                self.optimizer.load_state_dict(previous_opt);alpha=0.;root_kl=0.
        else:
            with torch.no_grad():
                current=root_distribution(self.model,*probe)[5];root_kl=float((previous*(previous.log()-current.log())).sum())
        delta=torch.cat([(p.detach()-a).flatten() for p,a in zip(self.params,initial)])
        # 共有Actor本体と構造・提案条件層の更新を別々に監視する。
        module_grad={};module_update={};offset=0
        for name,p in self.model.named_parameters():
            if not p.requires_grad:continue
            group='count' if name.startswith('count.') else name.split('.')[0]
            n=p.numel();module_grad[group]=module_grad.get(group,0.)+float(g[offset:offset+n].square().sum())
            module_update[group]=module_update.get(group,0.)+float(delta[offset:offset+n].square().sum());offset+=n
        module_grad={k:v**.5 for k,v in module_grad.items()};module_update={k:v**.5 for k,v in module_update.items()}
        # この標本のbaselineは更新前の値。現在報酬でbaselineを更新してからActorへ差し引かない。
        for t in trajectory:self.baseline.update(t['baseline_key'],record['final_reward']-t['prefix'])
        self.step+=1;curriculum=self.curriculum.observe(self.step,record)
        return dict(update=self.step,episode=(self.step-1)//self.config['steps_per_episode']+1,
            step_in_episode=(self.step-1)%self.config['steps_per_episode']+1,
            Actor_loss=float(actor.detach()),regularizer_loss=float(regularizer.detach()),Actual_RD_loss=-record['final_reward'],
            reward=record['final_reward'],root_reward=record['root_reward'],follow_gain=record['final_reward']-record['root_reward'],
            Actual_compression_percent=record['actions'][-1]['Actual_compression_percent'],PG_l2=float(g.norm()),
            regularizer_l2=float(gr.norm()),PG_regularizer_cosine=float(torch.dot(g,gr)/(g.norm()*gr.norm()+1e-30)),
            part_gradient_l2=per_part,proposal_adapter_gradient_l2=projection_norm,
            Root_follow_PG_cosine=root_follow_cosine,follow_PG_l2=float(follow_g.norm()),
            module_PG_l2=module_grad,module_update_l2=module_update,
            gradient_before_clip=norm,gradient_after_clip=clipped_norm,clipped=norm>self.config['clip'],
            parameter_update_l2=float(delta.norm()),accepted=accepted,step_fraction=alpha,root_coarse_KL=root_kl,
            lr=self.optimizer.param_groups[0]['lr'],curriculum=curriculum)
    def payload(self,protocol):
        value=dict(schema='route9_actual_hierarchy',model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            config=self.config,protocol=protocol,step=self.step,baseline=self.baseline.values,curriculum=self.curriculum.state(),
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        if hasattr(self,'action_step'):value['action_step']=self.action_step
        if hasattr(self,'native_contract'):value['native_contract']=self.native_contract
        return value
    def resume(self,p):
        self.model.load_state_dict(p['model']);self.optimizer.load_state_dict(p['optimizer']);self.step=p['step']
        self.baseline.values=p['baseline'];self.curriculum.load(p['curriculum'])
        if 'action_step' in p:self.action_step=p['action_step']
        torch.set_rng_state(p['torch_rng']);np.random.set_state(p['numpy_rng']);random.setstate(p['python_rng'])


def restore(path):
    p=torch.load(path,map_location='cpu');m=EditingPolicy();m.load_state_dict(p['model']);m.eval();return m,p
