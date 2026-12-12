"""Actualを定数とする独立Root学習と条件付き2軌跡REINFORCE。"""
import copy
import random
import numpy as np
import torch
from experiments.route9.learning import gradient
from experiments.route9.sampling import root_distribution
from experiments.route9.curriculum import Curriculum
from .policy import SplitPolicy
from .curriculum import SuccessCurriculum


def objective(info, mode='worst'):
    costs = [info['metrics'][m]['log_rate_cost'] for m in ('d1', 'd2')]
    if mode == 'worst':
        return -max(costs)
    if mode == 'joint':
        # worstと両指標平均を同じ尺度で扱う。これは明示的な別目的である。
        return -.5 * (max(costs) + .5 * sum(costs))
    raise ValueError(mode)


def conditional_loss(tokens, rewards, root_reward):
    """独立な相手軌跡を行動非依存baselineにする。2本の平均勾配を返す。"""
    loss = tokens[0][0]['logp'] * 0 if tokens[0] else torch.tensor(0.)
    for i, trajectory in enumerate(tokens):
        for t in trajectory:
            advantage = rewards[i] - rewards[1-i] - (t['prefix_objective'] - root_reward)
            loss = loss - .5 * advantage * t['logp']
    return loss


def root_objective(info,config):
    if config.get('root_reward')=='relative_pareto':
        return -max(info['metrics'][m]['log_rate_cost']-
                    info['reference_metrics'][m]['log_rate_cost'] for m in ('d1','d2'))
    return objective(info,config['reward_mode'])


def follow_advantage(tokens, rewards, i, token, reference, stratified):
    if stratified:
        # π(a|群)で独立に観測した報酬へπ(群)を掛け、∇log π(a)を使う。
        return token['stratum_mass']*(rewards[i]-reference)
    if len(tokens)==2:
        return .5*(rewards[i]-rewards[1-i]-(token['prefix_objective']-reference))
    return rewards[i]-token['prefix_objective']


class Learner:
    def __init__(self, checkpoint, config):
        self.config = config
        self.model = SplitPolicy(checkpoint, config['freeze_root'], config.get('candidate_mode') == 'coverage')
        self.anchor = copy.deepcopy(self.model.root).requires_grad_(False).eval()
        self.root_params = [p for p in self.model.root.parameters() if p.requires_grad]
        self.follow_params = [p for p in self.model.follow.parameters() if p.requires_grad]
        if self.model.coverage is not None:
            self.follow_params.extend(self.model.coverage.parameters())
        self.root_opt = torch.optim.Adam(self.root_params, lr=config['lr']) if self.root_params else None
        self.follow_opt = torch.optim.Adam(self.follow_params, lr=config['lr'])
        self.step = 0
        self.baselines = {}
        self.curriculum = (SuccessCurriculum if config.get('curriculum_mode')=='success' else Curriculum)(config)
        torch.manual_seed(config['seed']); np.random.seed(config['seed']); random.seed(config['seed'])

    def update(self, root_token, root_info, runs, probe, dataset):
        mode = self.config['reward_mode']
        rr = objective(root_info, mode)
        # 初期方策の訓練時Actualを参照し、教師の正解行動ラベルにはしない。
        root_target=root_objective(root_info,self.config)
        rewards = [x['objective'] for x in runs]
        key = dataset
        baseline = self.baselines.get(key, 0.)
        root_loss = -(root_target-baseline)*root_token['logp']
        follow_tokens = [x['tokens'] for x in runs]
        follow_reference=0. if self.config.get('follow_reward')=='relative_pareto' else rr
        stratified=self.config.get('stratified_dispersion',False)
        if len(runs) == 2 and not stratified:
            follow_loss = conditional_loss(follow_tokens, rewards, follow_reference)
        else:
            follow_loss = root_token['logp'].detach()*0
            for i,trajectory in enumerate(follow_tokens):
                for t in trajectory:
                    follow_loss = follow_loss-follow_advantage(follow_tokens,rewards,i,t,follow_reference,stratified)*t['logp']
        with torch.no_grad():
            reference = root_distribution(self.anchor, *probe)[5]
        current = root_distribution(self.model.root, *probe)[5]
        anchor_kl = (reference*(reference.log()-current.log())).sum()
        old_root_opt = copy.deepcopy(self.root_opt.state_dict()) if self.root_opt else None
        root_total = root_loss + self.config['anchor_beta']*anchor_kl
        before = {k:v.detach().clone() for k,v in self.model.state_dict().items()}
        logs = {}
        # 実測方策勾配とanchor正則化を分離し、正則化の支配を検出する。
        logs['anchor_PG'] = float(gradient(self.config['anchor_beta']*anchor_kl,self.root_params).norm()) if self.root_params else 0.
        parts={}
        for i,trajectory in enumerate(follow_tokens):
            for t in trajectory:
                advantage=follow_advantage(follow_tokens,rewards,i,t,follow_reference,stratified)
                for name,lp in t.get('parts',{}).items():parts[name]=parts.get(name,lp*0)-advantage*lp
        logs['follow_part_PG']={name:float(gradient(loss,self.follow_params).norm()) for name,loss in parts.items()}
        for name, params, opt, loss in [('root',self.root_params,self.root_opt,root_total),
                                        ('follow',self.follow_params,self.follow_opt,follow_loss)]:
            logs[name+'_PG'] = float(gradient(root_loss if name=='root' else follow_loss, params).norm()) if params and loss.requires_grad else 0.
            if opt is None or not loss.requires_grad:
                logs[name+'_clip'] = False
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(params, self.config['clip'], error_if_nonfinite=True))
            logs[name+'_clip'] = norm > self.config['clip']
            logs[name+'_gradient_before_clip'] = norm
            logs[name+'_gradient_after_clip'] = float(torch.cat([p.grad.flatten() for p in params if p.grad is not None]).norm())
            opt.step()
        # anchorは初期方策への継続制限。今回状態のKLだけで全入力の保護を保証しない。
        alpha = 1.
        if self.root_params and self.config['anchor_limit']:
            proposed = copy.deepcopy(self.model.root.state_dict())
            for attempt in range(14):
                alpha = 2.**(-attempt)
                with torch.no_grad():
                    for name, value in self.model.root.state_dict().items():
                        value.copy_(before['root.'+name]+alpha*(proposed[name]-before['root.'+name]))
                    p = root_distribution(self.model.root, *probe)[5]
                    value = float((reference*(reference.log()-p.log())).sum())
                if value <= max(self.config['anchor_limit'],float(anchor_kl.detach()))+1e-8:
                    break
            else:
                with torch.no_grad():
                    for name,value in self.model.root.state_dict().items():value.copy_(before['root.'+name])
                self.root_opt.load_state_dict(old_root_opt);alpha=0.
        self.baselines[key] = root_target if key not in self.baselines else .9*baseline+.1*root_target
        self.step += 1
        for name in ('root','follow'):
            logs[name+'_update'] = sum(float((v-before[k]).square().sum()) for k,v in self.model.state_dict().items() if k.startswith(name+'.'))**.5
        if self.model.coverage is not None:
            logs['coverage_update'] = float((self.model.coverage.weight.detach()-before['coverage.weight']).norm())
        logs.update(root_objective=root_target, original_root_objective=rr, objective=float(np.mean(rewards)), root_baseline=baseline,
                    anchor_KL=float(anchor_kl.detach()), root_step_fraction=alpha,
                    Actor_loss=float(root_loss.detach()+follow_loss.detach()))
        chosen=runs[0]['record']['actions'][0]['action']
        with torch.no_grad():
            rows,_,_,_,_,joint,_=root_distribution(self.model.root,*probe)
            index=next(i for i,a in enumerate(rows) if all(a[k]==chosen[k] for k in ('family','n0','n1')))
            logs['sampled_Root_probability_before']=float(root_token['logp'].exp())
            logs['sampled_Root_probability_after']=1. if self.config.get('greedy_frozen_root') else float(joint[index])
        observed=copy.copy(runs[0]['record'])
        if self.config.get('curriculum_mode')=='success' and len(runs)==2:
            observed['actions']=[runs[0]['record']['actions'][0]]+[a for run in runs for a in run['record']['actions'][1:]]
            observed['final_reward']=float(np.mean([r['record']['final_reward'] for r in runs]))
        logs['curriculum']=self.curriculum.observe(self.step, observed)
        return logs

    def payload(self):
        return dict(schema='route9_refine_split_v1',model=self.model.state_dict(),anchor=self.anchor.state_dict(),
                    root_optimizer=self.root_opt.state_dict() if self.root_opt else None,
                    follow_optimizer=self.follow_opt.state_dict(),step=self.step,config=self.config,
                    baselines=self.baselines,curriculum=self.curriculum.state(),torch_rng=torch.get_rng_state(),
                    numpy_rng=np.random.get_state(),python_rng=random.getstate())

    def resume(self,p):
        if p['config'] != self.config: raise ValueError('再開設定が不一致')
        self.model.load_state_dict(p['model']);self.anchor.load_state_dict(p['anchor'])
        if self.root_opt:self.root_opt.load_state_dict(p['root_optimizer'])
        self.follow_opt.load_state_dict(p['follow_optimizer']);self.step=p['step'];self.baselines=p['baselines']
        self.curriculum.load(p['curriculum']);torch.set_rng_state(p['torch_rng'])
        np.random.set_state(p['numpy_rng']);random.setstate(p['python_rng'])
