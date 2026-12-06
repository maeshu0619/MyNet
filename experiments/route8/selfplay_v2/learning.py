"""Actualによる共有Root・独立継続学習。教師行動は更新しない。"""
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from models.route8.self_v2 import Policy, decision, paired_loss
from experiments.route8.selfplay.environment import reward
from experiments.route8.selfplay_v2.actions import roots, proposals, features, key


def choose(model, env, phase, config, mode='sample'):
    seed = int(np.random.randint(0, 2**31-1)) if mode == 'sample' else int(config.get('proposal_seed', 831))+phase
    rows = roots(env.inp) if phase == 0 else proposals(env.points, env.inp, env.native, seed, config.get('width', .01))
    omitted = 0
    if phase and config.get('fine_quota') is not None:
        # 等価と未確認の位置を統合せず、count層別の候補生成予算で間引く。
        # 独立proposal乱数を保存し、同じ規則を訓練・未知入力の両方で使う。
        rng = np.random.RandomState(seed ^ 104729);groups_by_count = {}
        for i, a in enumerate(rows):
            if a['family'] in ('FineAdd', 'FinePrune'):
                groups_by_count.setdefault((a['family'], a['n0'], a['n1']), []).append(i)
        remove = set()
        for ids in groups_by_count.values():
            quota = config['fine_quota']
            if len(ids) > quota:
                keep = set(rng.choice(ids, quota, replace=False).tolist())
                remove.update(i for i in ids if i not in keep)
        omitted = len(remove);rows = [a for i, a in enumerate(rows) if i not in remove]
    merged = []
    if phase:
        rows, merged = env.merge_verified(rows)
    inp = features(env.inp, env.entry, rows, None if phase == 0 else env.points, env.native, phase, config['features'])
    p, prior, kl, labels, groups, pf = model.probabilities(inp, [a['family'] for a in rows],
        config.get('temperature', 2.), config.get('epsilon', .1))
    i = decision(p, prior, groups, pf, mode, phase=phase)
    lp = torch.distributions.Categorical(probs=p).log_prob(torch.tensor(i))
    audit = dict(action=rows[i], index=i, phase=phase, proposal_seed=seed, candidates=len(rows),
        candidate_sha256=__import__('hashlib').sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        family_prob={name: float(prob.detach()) for name, prob in zip(labels, pf)},
        probability=float(p[i].detach()), log_probability=float(lp.detach()),
        prior_probability=float(prior[i]), KL=float(kl.detach()),
        normalized_uncertainty=float((-(p*p.log()).sum()/p.new_tensor(max(len(rows), 2)).log()).detach()),
        verified_equivalents=merged, fine_proposal_omitted=omitted, quality_used_for_selection=False)
    return rows[i], dict(logp=lp, kl=kl, phase=phase), audit


def execute(env, a, audit, prefix):
    row, done = env.transition(a, root=audit['phase'] == 0)
    r, info = reward(env.frame.base, row)
    if env.invalid:
        r = prefix-.1
        info = dict(info, invalid_realization_penalty=.1)
    audit.update(reward_before=prefix, reward_after=r, reward=info, bits=row['bits'],
        d1_psnr=row['d1_psnr'], d2_psnr=row['d2_psnr'], invalid=env.invalid,
        Actual_compression_percent=100*(row['bits']/env.initial['baseline']['bits']-1),
        operations=env.last_operations)
    return r, row, done


def rollout(model, env, voxel, config, mode='sample', paired=True):
    env.prepare(voxel);start = time.perf_counter()
    a, troot, audit = choose(model, env, 0, config, mode)
    rr, rootrow, done = execute(env, a, audit, 0.)
    root_state = env.snapshot();branches = []
    for branch in range(2 if paired and mode == 'sample' else 1):
        env.restore(root_state);r = rr;row = rootrow;actions = [];trajectory = []
        if not done:
            for phase in range(1, config.get('max_actions', 3)):
                a, t, aa = choose(model, env, phase, config, mode)
                r, row, stop = execute(env, a, aa, r)
                t['prefix'] = aa['reward_before'];trajectory.append(t);actions.append(aa)
                if stop:
                    break
        branches.append(dict(trajectory=trajectory, reward=r, final=row, actions=actions))
    record = dict(dataset=env.entry['dataset'], source=env.entry['source'], voxel=voxel, root=audit,
        branches=[{k: v for k, v in b.items() if k != 'trajectory'} for b in branches],
        seconds=time.perf_counter()-start, paired=paired and mode == 'sample')
    return dict(root=troot, root_reward=rr, branches=branches), record


def vector_grad(loss, parameters, retain=True):
    values = torch.autograd.grad(loss, parameters, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if v is None else v).reshape(-1) for p, v in zip(parameters, values)])


class Learner:
    def __init__(self, initial, config):
        torch.set_num_threads(2);torch.manual_seed(config.get('seed', 938));np.random.seed(config.get('seed', 938));random.seed(config.get('seed', 938))
        self.model = Policy();old = torch.load(initial, map_location='cpu')
        missing, unexpected = self.model.load_state_dict(old['model'], strict=False)
        if missing != ['sparse.weight'] or unexpected:
            raise ValueError('旧自己探索Actorと重みの対応が不一致: '+str((missing, unexpected)))
        self.model.configure_action_units(config.get('action_units'), convert_weights=True)
        self.optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=config.get('lr', 1e-4))
        self.step = 0;self.config = copy.deepcopy(config)

    def update(self, runs):
        losses, regularizers, roots_only, follows_only = [], [], [], []
        compare_roots = self.config.get('independent_roots', False)
        if compare_roots:
            if len(runs) != 2 or len({(r['source'], r['voxel']) for _, r in runs}) != 1:
                raise ValueError('Root比較は同一GT/量子化条件から独立に生成した2組が必要')
        for index, (run, record) in enumerate(runs):
            root, bs = run['root'], run['branches']
            reference = float(np.mean([b['reward'] for b in runs[1-index][0]['branches']])) if compare_roots else 0.
            if len(bs) == 2:
                pg = paired_loss(root['logp'], bs, root_baseline=reference)
                rootpg = -root['logp']*(np.mean([b['reward'] for b in bs])-reference)
            else:
                b = bs[0];rootpg = -root['logp']*(b['reward']-reference);pg = rootpg
                for t in b['trajectory']:
                    pg = pg-(b['reward']-t['prefix'])*t['logp']
            reg = root['kl']
            for b in bs:
                reg = reg+sum((t['kl'] for t in b['trajectory']), root['kl']*0)/len(bs)
            losses.append(pg);regularizers.append(reg);roots_only.append(rootpg);follows_only.append(pg-rootpg)
        pg = torch.stack(losses).mean();kl = torch.stack(regularizers).mean()
        reg = self.config.get('kl_beta', 1e-5)*kl
        params = [p for p in self.model.parameters() if p.requires_grad]
        gp = vector_grad(pg, params);gk = vector_grad(reg, params)
        gr = vector_grad(torch.stack(roots_only).mean(), params);gf = vector_grad(torch.stack(follows_only).mean(), params)
        before = torch.cat([p.detach().flatten().clone() for p in params])
        self.optimizer.zero_grad(set_to_none=True);(pg+reg).backward()
        norm = float(torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True));self.optimizer.step();self.step += 1
        delta = torch.cat([p.detach().flatten() for p in params])-before
        bs = [b for _, r in runs for b in r['branches']]
        return dict(update=self.step, Actor_loss=float(pg.detach()), KL_loss=float(reg.detach()), KL=float(kl.detach()),
            gradient_l2=norm, clipped=norm > 5, PG_gradient_l2=float(gp.norm()), KL_gradient_l2=float(gk.norm()),
            Root_gradient_l2=float(gr.norm()), Follow_gradient_l2=float(gf.norm()),
            gradient_cosine=float(torch.dot(gp, gk)/(gp.norm()*gk.norm()+1e-30)),
            Root_Follow_cosine=float(torch.dot(gr, gf)/(gr.norm()*gf.norm()+1e-30)),
            parameter_update_l2=float(delta.norm()), reward=float(np.mean([b['reward'] for b in bs])),
            Actual_compression_percent=float(np.mean([b['actions'][-1]['Actual_compression_percent'] if b['actions'] else r['root']['Actual_compression_percent'] for _, r in runs for b in r['branches']])),
            improvement_fraction=float(np.mean([b['reward'] > r['root']['reward_after'] for _, r in runs for b in r['branches']])),
            config=copy.deepcopy(self.config))

    def save(self, path, protocol):
        d = dict(schema='route8_self_v2', model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            step=self.step, config=self.config, protocol=protocol, torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(), python_rng=random.getstate())
        path = Path(path);tmp = path.with_suffix('.tmp');torch.save(d, tmp);tmp.replace(path)

    def resume(self, path):
        d = torch.load(path, map_location='cpu');self.model.load_state_dict(d['model']);self.optimizer.load_state_dict(d['optimizer'])
        self.step = d['step'];self.config = d['config'];self.model.configure_action_units(self.config.get('action_units'))
        torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])


def restore(path):
    d = torch.load(path, map_location='cpu')
    if d['schema'] != 'route8_self_v2':
        raise ValueError('v2 checkpointではない')
    model = Policy();model.load_state_dict(d['model']);model.configure_action_units(d['config'].get('action_units'))
    model.eval();return model, d
