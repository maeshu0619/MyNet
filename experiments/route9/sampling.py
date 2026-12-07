"""Family→疎な階層位置→Amountの選択。未実行の候補をActual評価しない。"""
import math
import time
import numpy as np
import torch
from experiments.route8.selfplay.actions import roots,features
from .geometry import SparseState


def categorical(scores,temperature,epsilon,prior=None):
    if prior is None:return torch.distributions.Categorical(probs=(1-epsilon)*(scores/temperature).softmax(0)+epsilon/len(scores))
    prior=prior.to(scores)
    prior=prior/prior.sum()
    return torch.distributions.Categorical(probs=(1-epsilon)*(scores/temperature).softmax(0)+epsilon*prior)


def kl(p,prior=None):
    q=torch.ones_like(p.probs)/len(p.probs) if prior is None else prior.to(p.probs)
    q=q/q.sum();return (p.probs*(p.probs.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum()


def root_distribution(model,inp,entry,settings):
    rows=roots(inp,'novel');inputs=features(inp,entry,rows)
    scores=model(*inputs);labels=sorted(set(r['family'] for r in rows))
    groups=[torch.tensor([i for i,r in enumerate(rows) if r['family']==label]) for label in labels]
    z=scores/settings['temperature'];fs=torch.stack([torch.logsumexp(z[g],0)-math.log(len(g)) for g in groups])
    family=categorical(fs,1.,settings['epsilon']);joint=torch.zeros_like(z)
    conditionals=[categorical(z[g],1.,settings['epsilon']) for g in groups]
    for i,g in enumerate(groups):joint=joint.index_copy(0,g,family.probs[i]*conditionals[i].probs)
    reg=kl(family)+sum(family.probs[i]*kl(c) for i,c in enumerate(conditionals))
    return rows,labels,groups,family,conditionals,joint,reg


def pick(c,greedy):return int(c.probs.argmax()) if greedy else int(c.sample())


def location(model,state,family,settings,remaining,greedy=False):
    leaves=state.leaves[family];n=len(leaves);height=max(1,int(np.ceil(np.log2(max(int(leaves.max())+1,2)))))
    epsilon=settings['epsilon'];temperature=settings['temperature']
    # 一様leafとの混合分布を周辺化する。探索でsampleした位置にも正確な方策勾配を与える。
    uniform_target=None
    if not greedy and float(torch.rand(()))<epsilon:uniform_target=int(torch.randint(n,()))
    selected=np.arange(n);logp=None;regs=[];path=[];scored=0
    prior_prob=np.asarray([state.env.native.get(tuple(c),.5) for c in leaves])
    for level in range(height,0,-1):
        if getattr(state.env,'fast_index',False):
            from .array_ops import unique_rows
            children,inverse=unique_rows(leaves[selected]//(2**(level-1)),return_inverse=True)
        else:children,inverse=np.unique(leaves[selected]//(2**(level-1)),axis=0,return_inverse=True)
        groups=[selected[inverse==i] for i in range(len(children))]
        reps=[];descriptors=[]
        for ids in groups:
            values=leaves[ids];center=values.mean(0);rep=values[np.argmin(((values-center)**2).sum(1))]
            reps.append(state.descriptor(family,rep));p=prior_prob[ids]
            extreme=p.max() if family in ('Add','FineAdd') else p.min()
            descriptors.append([(level-1)/height,np.log1p(len(ids))/np.log1p(n),p.mean(),extreme])
        scores=model(*state.tensors(reps,1,remaining,descriptors));scored+=len(reps)
        c=categorical(scores,temperature,0.)
        if uniform_target is None:index=pick(c,greedy)
        else:index=next(i for i,ids in enumerate(groups) if uniform_target in ids)
        term=c.log_prob(torch.tensor(index));logp=term if logp is None else logp+term
        prior=torch.tensor([len(ids) for ids in groups],dtype=scores.dtype);regs.append(kl(c,prior))
        path.append(dict(level=level,child=index,choices=len(groups),leaves=len(selected)))
        selected=groups[index]
        if len(selected)==1:break
    # stride=1では重複のないX2 leafが一意に決まる。
    if len(selected)!=1:raise RuntimeError('階層位置が一意でない')
    mixture=torch.logaddexp(logp+math.log1p(-epsilon),logp.new_tensor(math.log(epsilon)-math.log(n)))
    return leaves[selected[0]],mixture,sum(regs),path,scored


def choose(model,env,phase,config,settings,budget,greedy=False):
    started=time.perf_counter()
    if phase==0:
        rows,labels,groups,family,conditional,joint,reg=root_distribution(model,env.inp,env.entry,settings)
        k=pick(family,greedy);j=pick(conditional[k],greedy);i=int(groups[k][j])
        lp=family.log_prob(torch.tensor(k))+conditional[k].log_prob(torch.tensor(j))
        record=dict(action=rows[i],family_probability=dict(zip(labels,map(float,family.probs.detach()))),
            scored_candidates=len(rows),materialized_templates=0,family_prototypes=0,count_candidates_available=len(rows),
            location_path=[],proposal='v1-compatible Root')
        return rows[i],dict(logp=lp,parts={'Root':lp},regularizer=reg,root_inputs=env.inp),dict(record,proposal_seconds=time.perf_counter()-started)
    state=SparseState(env,budget);remaining=(config['max_decisions']-phase)/config['max_decisions']
    count_rows=state.count_rows();stop=dict(kind='Count',family='Stop',n0=state.n0,n1=state.n1,ratio0=1.,ratio1=1.)
    proxies=[stop];family_names=['Stop']
    if count_rows:proxies.append(count_rows[len(count_rows)//2]);family_names.append('Count')
    for name,leaves in state.leaves.items():
        if not len(leaves):continue
        # プロトタイプはFamilyの条件付けだけ。位置の採択は次の学習済み階層分布が行う。
        rows=state.templates(name,leaves[len(leaves)//2],(1,))
        if rows:proxies.append(rows[0]);family_names.append(name)
    scores=model(*state.tensors(proxies,0,remaining));family=categorical(scores,settings['temperature'],settings['epsilon'])
    index=pick(family,greedy);name=family_names[index];family_lp=family.log_prob(torch.tensor(index));reg=kl(family)
    lp=family_lp;parts={'Family':family_lp};path=[];scored=len(proxies);count=0
    if name=='Stop':action=stop
    else:
        if name=='Count':rows=count_rows
        else:
            coord,where_lp,where_reg,path,amount_scored=location(model,state,name,settings,remaining,greedy)
            parts['Where']=where_lp;lp=lp+where_lp;reg=reg+where_reg;scored+=amount_scored
            rows=state.templates(name,coord,config['scopes'])
            if not rows:raise RuntimeError('合法leafに合法templateがない')
        values=model(*state.tensors(rows,2,remaining));scored+=len(rows);count=len(rows)
        prior=None
        if name=='Count':
            delta=values.new_tensor([(a['ratio0']-1)**2+(a['ratio1']-1)**2 for a in rows])
            prior=(-delta/(2*settings['count_width']**2)).softmax(0)
        amount=categorical(values,settings['temperature'],settings['epsilon'],prior)
        # 推論は学習NNのscoreで決定する。探索用の一様/局所混合をGT品質選択と混同しない。
        j=int(values.argmax()) if greedy else pick(amount,False)
        amount_lp=amount.log_prob(torch.tensor(j));parts['Amount']=amount_lp;lp=lp+amount_lp;reg=reg+kl(amount)
        action=rows[j]
    audit=dict(action=action,family_probability=dict(zip(family_names,map(float,family.probs.detach()))),
        scored_candidates=scored,materialized_templates=count,family_prototypes=len(proxies)-1-int(bool(count_rows)),
        count_candidates_available=len(count_rows),location_path=path,
        proposal='learned sparse hierarchy; only selected prefix materialized',proposal_seconds=time.perf_counter()-started)
    return action,dict(logp=lp,parts=parts,regularizer=reg),audit
