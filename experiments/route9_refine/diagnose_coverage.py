"""訓練フレームで同じX2セル数の連続・分散Pruneを少数だけ実測する。"""
import argparse
import json
from pathlib import Path

import torch

from experiments.route8.selfplay.environment import reward
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.fast_worker import FastWorker
from experiments.route9.geometry import SparseState
from experiments.route9.sampling import choose
from utils.bdrate.io import save_json, sha256
from .coverage import LocalCoverage, dispersed_prune
from .policy import SplitPolicy
from .run import PARETO_MODEL, SOURCE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', nargs='+', type=int, default=[4,16])
    parser.add_argument('--dispersed-only', action='store_true')
    options = parser.parse_args()
    if any(size < 2 for size in options.sizes):
        parser.error('--sizesの各値は2以上です')
    output = options.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    payload = torch.load(PARETO_MODEL, map_location='cpu')
    policy = SplitPolicy(PARETO_MODEL, freeze_root=True).eval()
    config = payload['refine_config']
    contract = payload['native_contract']
    protocol = json.loads((SOURCE/'protocol.json').read_text())
    train = [next(r for r in protocol['train'] if r['entry']['dataset']=='8i' and r['entry']['sequence']==seq)
             for seq in ('longdress','loot','soldier')]
    settings = dict(temperature=2.,epsilon=.1,count_width=.02)
    conditions = list(zip(train, (1.5,2.,3.)))
    worker = FastWorker(output/'native',contract['signature']['backend'],contract['signature']['threads'])
    results = []
    try:
        if worker.contract != contract['contract']:
            raise ValueError('比較元とNative条件が異なる')
        for record, voxel in conditions:
            env = FastEnvironment(output/record['entry']['id'],record,worker)
            try:
                env.prepare(voxel)
                with torch.no_grad():
                    action, _, _ = choose(policy,env,0,config,settings,1024,True)
                root, _ = env.transition(action, root=True)
                if env.invalid:
                    raise RuntimeError('Rootの合法Count実現に失敗')
                _, root_quality = reward(env.frame.base,root)
                state = SparseState(env,1024)
                coverage = LocalCoverage(env.grid)
                plans = []
                dispersed = dispersed_prune(state,coverage,options.sizes)
                for scope in options.sizes:
                    distant = next((a for a in dispersed if a['scope']==scope),None)
                    if distant is None:
                        continue
                    if not options.dispersed_only:
                        local = state.templates('Prune',distant['src'],[scope])
                        if local:
                            plans.append(dict(local[0],layout='contiguous'))
                    plans.append(distant)
                snapshot = {name:getattr(env,name) for name in ('points','current','inp','native','invalid')}
                for index, plan in enumerate(plans):
                    for name, value in snapshot.items():
                        setattr(env,name,value)
                    previous = env.actual_calls
                    edited, _ = env.transition(plan)
                    _, quality = reward(env.frame.base,edited)
                    delta = {m:quality['metrics'][m]['log_rate_cost']-root_quality['metrics'][m]['log_rate_cost']
                             for m in ('d1','d2')}
                    result = dict(frame=record['entry']['id'],voxel=voxel,action=plan,root=root,edited=edited,
                                  delta_bits=edited['bits']-root['bits'],delta_cost=delta,
                                  coverage=coverage.features(state,plan).tolist(),
                                  inside_quality_support=not quality['outside_support'] and not root_quality['outside_support'],
                                  new_Actual_calls=env.actual_calls-previous)
                    save_json(output/record['entry']['id']/f'case_{index}.json',result)
                    results.append(result)
                    print(record['entry']['sequence'],voxel,plan['scope'],plan['layout'],result['delta_bits'],delta,flush=True)
            finally:
                env.close()
    finally:
        worker.close()
    save_json(output/'summary.json',dict(initial_sha256=sha256(PARETO_MODEL),native_contract=contract['contract'],
                                         purpose='training-frame candidate diagnostic only',sizes=options.sizes,results=results))


if __name__ == '__main__':
    main()
