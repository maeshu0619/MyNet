"""v1と同じActor・格子を使い、探索と正則化だけを明示設定する。"""
import hashlib
import json
import numpy as np
import torch
from experiments.route8.selfplay.actions import roots, proposals, features, FAMILIES, counts


def candidates(env, phase, config, greedy=False):
    if phase==0:
        return roots(env.inp, 'novel'), None
    if config.get('proposal', 'v1')=='v1':
        return proposals(env.points, env.inp, env.native), None
    from experiments.route8.selfplay_v2.actions import proposals as rotating
    seed = 831+phase if greedy else int(np.random.randint(0, 2**31-1))
    rows = rotating(env.points, env.inp, env.native, seed, limit=32)
    # 操作量候補はv1の6種類を維持し、空間被覆の変更と混同しない。
    n0, n1, n2 = counts(env.points)
    base = [dict(kind='Count',family='Stop',n0=n0,n1=n1,ratio0=n0/env.inp['n0'],ratio1=n1/env.inp['n1'])]
    for d0,d1 in ((-.01,0),(.01,0),(0,-.02),(0,.02),(-.02,-.02),(.02,.02)):
        a,b=round(n0*(1+d0)),round(n1*(1+d1))
        if n2<=b<=8*n2 and b<=a<=8*b:
            base.append(dict(kind='Count',family='Count',n0=a,n1=b,ratio0=a/env.inp['n0'],ratio1=b/env.inp['n1']))
    seen=set()
    for a in rows:
        if a['family'] in ('Stop','Count'):
            continue
        # 同じprefixでAdd/Prune座標集合が完全一致する候補だけを統合する。
        key=json.dumps([sorted(a['remove']),sorted(a['add'])])
        if key not in seen:
            seen.add(key);base.append(a)
    return base,seed


def distribution(model, inputs, rows, config):
    scores,labels,groups,family,mix=model.distribution(*inputs,[r['family'] for r in rows],
        config.get('temperature',2.),config.get('epsilon',.1))
    joint=torch.zeros_like(scores);prior=torch.zeros_like(scores)
    conditional_entropies=[]
    for k,g in enumerate(groups):
        conditional=mix(scores[g]);joint=joint.index_copy(0,g,family.probs[k]*conditional.probs)
        prior[g]=1./(len(groups)*len(g));conditional_entropies.append(family.probs[k]*conditional.entropy())
    entropy=family.entropy()+sum(conditional_entropies)
    kl=(joint*(joint.log()-prior.log())).sum()
    return scores,labels,groups,family,mix,joint,entropy,kl


def choose(model,env,phase,config,greedy=False):
    rows,seed=candidates(env,phase,config,greedy)
    inputs=features(env.inp,env.entry,rows,None if phase==0 else env.points,env.native)
    scores,labels,groups,family,mix,joint,entropy,kl=distribution(model,inputs,rows,config)
    k=int(family.probs.argmax()) if greedy else int(family.sample())
    conditional=mix(scores[groups[k]]);j=int(conditional.probs.argmax()) if greedy else int(conditional.sample())
    i=int(groups[k][j]);logp=family.log_prob(torch.tensor(k))+conditional.log_prob(torch.tensor(j))
    audit=dict(action=rows[i],index=i,phase=phase,proposal_seed=seed,candidates=len(rows),
        candidate_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        family_prob={s:float(p.detach()) for s,p in zip(labels,family.probs)},
        log_probability=float(logp.detach()),probability=float(logp.detach().exp()),
        entropy=float(entropy.detach()),KL=float(kl.detach()),quality_used_for_selection=False)
    return rows[i],dict(logp=logp,entropy=entropy,kl=kl,phase=phase,inputs=inputs,rows=rows),audit
