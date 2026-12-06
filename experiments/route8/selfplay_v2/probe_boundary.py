"""訓練フレームだけでcount探索境界を診断する。Network成果とは呼ばない。"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from experiments.route8.selfplay_v2.environment import Environment
from experiments.route8.selfplay_v2.learning import restore, choose
from experiments.route8.selfplay.environment import reward
from utils.bdrate.io import save_json


def main():
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, required=True);p.add_argument('--index', type=int, required=True);a = p.parse_args()
    protocol = json.loads((a.root/'protocol.json').read_text())
    choices = []
    for ds in ('8i', 'MVUB', 'UVG'):
        rows = [r for r in protocol['train'] if r['entry']['dataset'] == ds]
        choices += rows[:2] if ds == '8i' else rows[:1]
    rec = choices[a.index];v = rec['entry']['voxels'][4]
    folder = a.root/'boundary_probe'/str(a.index);folder.mkdir(parents=True, exist_ok=True)
    model, cp = restore(a.root/'initial.pth');env = Environment(a.root/'actual'/rec['entry']['id'], rec, protocol['reuse'])
    try:
        env.prepare(v)
        with torch.no_grad():
            initial, _, audit = choose(model, env, 0, cp['config'], 'hierarchical')
        if initial['family'] not in ('Count', 'StartPrune'):
            save_json(folder/'completed.json', dict(source=rec['entry']['source'], skipped=True, reason='Actor did not select a Prune-based Count root'));return
        rows = []
        for ratio in (.85, .80, .75):
            path = folder/('ratio_'+str(ratio)+'.json')
            if path.exists():
                rows.append(json.loads(path.read_text()));continue
            env.prepare(v);n0 = initial['n0'];n1 = round(env.inp['n1']*ratio)
            if not env.inp['n2'] <= n1 <= 8*env.inp['n2'] or not n1 <= n0 <= 8*n1:
                continue
            action = dict(kind='Count', family='Count', n0=n0, n1=n1, ratio0=n0/env.inp['n0'], ratio1=n1/env.inp['n1'])
            result, _ = env.transition(action, root=True);r, info = reward(env.frame.base, result)
            row = dict(source=rec['entry']['source'], dataset=rec['entry']['dataset'], voxel=v, action=action,
                reward=r, reward_info=info, bits=result['bits'], d1_psnr=result['d1_psnr'], d2_psnr=result['d2_psnr'],
                Actual_compression_percent=100*(result['bits']/env.initial['baseline']['bits']-1),
                actual=result['actual'], invalid=env.invalid, diagnostic_not_network_performance=True)
            save_json(path, row);rows.append(row)
        save_json(folder/'completed.json', dict(source=rec['entry']['source'], rows=rows,
            original_network_root=initial, scope='training-only fixed counterfactual feasibility, not Validation/Test or BD-rate'))
    finally:
        env.close()


if __name__ == '__main__':
    main()
