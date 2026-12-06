"""品質比較・Teacher探索なしのv2推論。"""
import argparse
from pathlib import Path
import time
import torch
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route8.selfplay_v2.environment import Environment
from experiments.route8.selfplay_v2.learning import restore, choose
from utils.bdrate.io import save_json


def main():
    p = argparse.ArgumentParser();p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    p.add_argument('--voxel-size', type=float, required=True);p.add_argument('--peak', type=float, required=True)
    p.add_argument('--dataset', default='custom');a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('既存出力は保護する')
    started_all = time.perf_counter()
    a.output.mkdir(parents=True);e = entry(a.input, a.dataset, a.input.parent.name, 'inference', a.peak);e['voxels'] = [a.voxel_size]
    record = dict(entry=e, folder=str(a.output/'observations'), reuse=None)
    frame = Frame(record['folder'], e, evaluate_quality=False)
    try:
        frame.inputs(a.voxel_size)
        initial_calls = frame.calls
    finally:
        frame.close()
    env = Environment(a.output/'actual', record, quality=False);model, cp = restore(a.checkpoint)
    # 選択した推論規則はcheckpointのconfigに保存して使用する。
    mode = cp['config']['inference'];audits = [];started = time.perf_counter()
    try:
        env.prepare(a.voxel_size)
        for phase in range(cp['config']['max_actions']):
            with torch.no_grad():
                action, _, audit = choose(model, env, phase, cp['config'], mode)
            _, done = env.transition(action, root=phase == 0);audits.append(audit)
            if done:
                break
        save_json(a.output/'result.json', dict(entry=e, actions=audits, result=env.current,
            seconds=time.perf_counter()-started, end_to_end_seconds=time.perf_counter()-started_all,
            observation_seconds=started-started_all, initial_Actual_encodes=initial_calls,
            transition_Actual_encodes=env.actual_calls,
            quality_used_for_selection=False, teacher_search=False))
    finally:
        env.close()


if __name__ == '__main__':
    main()
