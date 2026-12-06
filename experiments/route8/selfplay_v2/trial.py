"""小型Actorの状態×行動表現を追加比較する。Testには一切触れない。"""
import argparse
import json
from pathlib import Path
import shutil
import time
import copy
from experiments.route8.selfplay_v2.run import setup, train_steps, evaluate_group, criterion
from utils.bdrate.io import save_json


def root_trial(host, jobs, hours):
    """同じGTの独立Rootを比較し、各Root後の継続比較も維持する。"""
    import torch
    from utils.bdrate.io import sha256
    protocol = copy.deepcopy(setup(host));root = host/'F_isolated'
    if (host/'frozen.json').exists():
        raise ValueError('Test後の追加学習は禁止')
    seed = host/'E_units.pth'
    if not seed.exists():
        raise ValueError('入力単位対照の初期短期checkpointが必要')
    root.mkdir(exist_ok=True);(root/'tmp').mkdir(exist_ok=True)
    if not (root/'protocol.json').exists():
        save_json(root/'protocol.json', protocol)
    folder = root/'training/F_roots';folder.mkdir(parents=True, exist_ok=True)
    if not (folder/'last.pth').exists():
        d = torch.load(seed, map_location='cpu');d['config']['independent_roots'] = True
        torch.save(d, folder/'last.pth')
        save_json(root/'lineage.json', dict(source=str(seed), sha256=sha256(seed), step=d['step'],
            change='same weights, optimizer and RNG; two independent Roots each with two independent continuations'))
    d = torch.load(folder/'last.pth', map_location='cpu');last = d['step'];config = d['config']
    started = time.perf_counter();cp = train_steps(root, protocol, 'F_roots', last+12, config, encode_budget=40)
    link = host/'training/F_roots'
    if not link.exists():
        link.symlink_to(folder, target_is_directory=True)
    fixed = host/'F_roots.pth'
    if not fixed.exists():
        shutil.copy2(cp, fixed)
    mode = config['inference']
    def evaluate(checkpoint, scope):
        summary = evaluate_group(root, checkpoint, protocol['validation'], scope, mode, jobs)
        link = host/'evaluations'/scope
        if not link.exists():
            link.symlink_to(root/'evaluations'/scope, target_is_directory=True)
        return summary
    summary = evaluate(fixed, 'ablation_full_F_roots');best = criterion(summary)
    history = [dict(checkpoint=str(fixed), criterion=best)]
    reference = json.loads((host/'evaluations/ablation_full_A_pair/summary.json').read_text())
    def vector(s):
        return {r['metric']: r['BD_percent'] for r in s if r['dataset'] == '8i' and r['method'] == 'V2_Network'
                and r['interpolator'] == 'akima' and r['strict_legacy_status'] == 'ok'}
    before, after = vector(reference), vector(summary)
    improving = set(after) == {'d1', 'd2'} and all(after[m] < before[m] for m in after)
    last = torch.load(cp, map_location='cpu')['step']
    if improving and time.perf_counter()-started < hours*3600:
        cp = train_steps(root, protocol, 'F_roots', last+8, config)
        fixed = host/('F_roots_%06d.pth' % (last+8))
        if not fixed.exists():
            shutil.copy2(cp, fixed)
        summary = evaluate(fixed, 'ablation_full_F_roots_%06d' % (last+8))
        history.append(dict(checkpoint=str(fixed), criterion=criterion(summary)))
    save_json(host/'F_roots_done.json', dict(history=history, criterion=min(r['criterion'] for r in history),
        qualification='two independent on-policy Roots; shared-root continuation comparison; four trajectories per optimizer update; Actual costs recorded; no Teacher labels'))


def units_trial(host, jobs, hours):
    """訓練候補のRMSで行動入力単位を校正。教師順位・品質値は使用しない。"""
    import numpy as np
    import torch
    from experiments.native_rd_search.pilot import header
    from experiments.route8.selfplay_v2.actions import roots
    from models.route7.features import action_features
    from utils.bdrate.io import sha256
    protocol = copy.deepcopy(setup(host));values = [];sources = []
    if (host/'frozen.json').exists():
        raise ValueError('Test後の再調整は禁止')
    for record in protocol['train']:
        path = Path(record['folder'])/'teacher.json';data = json.loads(path.read_text())
        # 既存観測ファイルの物理header/countだけを読み、教師の選択結果は読み込まない。
        for baseline, prune in zip(data['baseline'], data['Prune100']):
            if baseline['voxel_size'] != prune['voxel_size']:
                raise ValueError('観測の量子化条件が不一致')
            n0, n1 = header(prune['actual']['streams'][1])['counts']
            n2 = len(np.load(prune['actual']['low'], mmap_mode='r'))
            values.append(action_features(roots(dict(n0=n0, n1=n1, n2=n2, baseline=baseline))))
        sources.append(dict(path=str(path), sha256=sha256(path)))
    array = np.concatenate(values);rms = np.sqrt(np.mean(array.astype(np.float64)**2, axis=0))
    rms[8:] = 1.;rms[rms == 0] = 1.
    save_json(host/'action_unit_calibration.json', dict(units=rms.tolist(), rows=len(array),
        sources=sources, split='train only', Teacher_labels_used=False, Test_used=False))
    root = host/'E_isolated';root.mkdir(exist_ok=True);(root/'tmp').mkdir(exist_ok=True)
    if not (root/'protocol.json').exists():
        save_json(root/'protocol.json', protocol)
    mode = json.loads((host/'screen_selection.json').read_text())['mode']
    config = dict(protocol['config'], features='A', paired=True, inference=mode, action_units=rms.tolist())
    # 既存学習済み重みでも、単位変換前後の初期Forwardを実入力で照合する。
    from experiments.route8.selfplay_v2.learning import Learner
    from experiments.route8.selfplay_v2.actions import features
    from experiments.route8.frame import Frame
    record = protocol['train'][0];frame = Frame(record['folder'], record['entry'], record.get('reuse'))
    try:
        inp = frame.inputs(record['entry']['voxels'][0]);rows = roots(inp)
        inputs = features(inp, record['entry'], rows, phase=0, mode='A')
        raw = Learner(protocol['initial'], dict(config, action_units=None)).model
        normalized = Learner(protocol['initial'], config).model
        with torch.no_grad():
            left, right = raw(*inputs), normalized(*inputs)
            p0 = raw.probabilities(inputs, [r['family'] for r in rows])[0]
            p1 = normalized.probabilities(inputs, [r['family'] for r in rows])[0]
        if not torch.allclose(left, right, atol=1e-5, rtol=1e-5) or not torch.allclose(p0, p1, atol=1e-6):
            raise RuntimeError('入力単位変換で初期方策が変化した')
        save_json(host/'E_initial_match.json', dict(score_max_abs=float((left-right).abs().max()),
            probability_max_abs=float((p0-p1).abs().max()), source=record['entry']['source'],
            pretrained_sha256=sha256(protocol['initial']), Actual_encodes=frame.calls))
    finally:
        frame.close()
    started = time.perf_counter();cp = train_steps(root, protocol, 'E_units', 16, config, encode_budget=12)
    link = host/'training/E_units'
    if not link.exists():
        link.symlink_to(root/'training/E_units', target_is_directory=True)
    fixed = host/'E_units.pth'
    if not fixed.exists():
        shutil.copy2(cp, fixed)
    def evaluate(checkpoint, scope):
        s = evaluate_group(root, checkpoint, protocol['validation'], scope, mode, jobs)
        link = host/'evaluations'/scope
        if not link.exists():
            link.symlink_to(root/'evaluations'/scope, target_is_directory=True)
        return s
    summary = evaluate(fixed, 'ablation_full_E_units');history = [dict(checkpoint=str(fixed), criterion=criterion(summary))]
    reference = json.loads((host/'evaluations/ablation_full_A_pair/summary.json').read_text())
    def vector(s):
        return {r['metric']: r['BD_percent'] for r in s if r['dataset'] == '8i' and r['method'] == 'V2_Network'
                and r['interpolator'] == 'akima' and r['strict_legacy_status'] == 'ok'}
    before, after = vector(reference), vector(summary);best = criterion(summary)
    improving = set(after) == {'d1', 'd2'} and all(after[m] < before[m] for m in after)
    last = torch.load(cp, map_location='cpu')['step']
    for target in (last+12, last+24):
        if not improving or time.perf_counter()-started > hours*3600:
            break
        cp = train_steps(root, protocol, 'E_units', target, config)
        fixed = host/('E_units_%06d.pth' % target)
        if not fixed.exists():
            shutil.copy2(cp, fixed)
        summary = evaluate(fixed, 'ablation_full_E_units_%06d' % target)
        value = criterion(summary);history.append(dict(checkpoint=str(fixed), criterion=value))
        improving = value < best
        if improving:
            best = value
    save_json(host/'E_units_done.json', dict(history=history, initial_forward_preserved=True,
        calibration='training root action RMS; input-unit conversion with compensated pretrained weights',
        qualification='Actual on-policy updates; no Teacher ranking labels; full-nine Validation; no Test tuning'))


def main():
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=2);p.add_argument('--hours', type=float, default=1.0)
    p.add_argument('--action-units', action='store_true');p.add_argument('--compare-roots', action='store_true');a = p.parse_args()
    if a.compare_roots:
        root_trial(a.root, a.jobs, a.hours);return
    if a.action_units:
        units_trial(a.root, a.jobs, a.hours);return
    host = a.root;protocol = setup(host)
    # 並列対照は独立namespace。ホストの進行中Actualへは書き込まない。
    root = host/'D_isolated';root.mkdir(exist_ok=True);(root/'tmp').mkdir(exist_ok=True)
    protocol = copy.deepcopy(protocol)
    if not (root/'protocol.json').exists():
        save_json(root/'protocol.json', protocol)
    if (host/'frozen.json').exists():
        raise ValueError('新Test凍結後の改良は禁止')
    started = time.perf_counter();mode = json.loads((host/'screen_selection.json').read_text())['mode']
    config = dict(protocol['config'], features='D', paired=True, inference=mode)
    path = root/'D_pair.pth'
    cp = train_steps(root, protocol, 'D_pair', 16, config, encode_budget=12)
    link = host/'training/D_isolated'
    if not link.exists():
        link.symlink_to(root/'training/D_pair', target_is_directory=True)
    if not path.exists():
        shutil.copy2(cp, path)
    diagnostic = evaluate_group(root, path, protocol['validation'], 'D_screen', mode, a.jobs, [2, 4, 7])
    previous = [json.loads(p.read_text()) for p in (host/'evaluations').glob('ablation_*/summary.json')]
    previous = [r['mean_reward'] for r in previous if isinstance(r, dict) and 'mean_reward' in r]
    base = max(previous) if previous else float('-inf')
    if diagnostic['mean_reward'] <= base:
        save_json(host/'D_trial_done.json', dict(adopted=False, diagnostic=diagnostic, control_best_reward=base,
            reason='three-point Actual diagnostic did not improve; no expansion or Test tuning'))
        return
    summary = evaluate_group(root, path, protocol['validation'], 'ablation_full_D_pair', mode, a.jobs)
    def promote(checkpoint, scope):
        output = host/checkpoint.name
        if not output.exists():
            shutil.copy2(checkpoint, output)
        link = host/'evaluations'/scope
        if not link.exists():
            link.symlink_to(root/'evaluations'/scope, target_is_directory=True)
    promote(path, 'ablation_full_D_pair')
    link = host/'training/D_isolated'
    if not link.exists():
        link.symlink_to(root/'training/D_pair', target_is_directory=True)
    best = criterion(summary);history = [dict(checkpoint=str(path), criterion=best)]
    # 両指標が更新前を改善する時だけ追加学習。短期lossだけでは延長しない。
    initial = json.loads((host/'evaluations'/('initial_'+mode)/'summary.json').read_text())
    def vector(s):
        return {r['metric']: r['BD_percent'] for r in s if r['dataset'] == '8i' and r['method'] == 'V2_Network'
                and r['interpolator'] == 'akima' and r['strict_legacy_status'] == 'ok'}
    before, current = vector(initial), vector(summary)
    improving = set(current) == {'d1', 'd2'} and all(current[m] < before[m] for m in current)
    import torch
    last = torch.load(cp, map_location='cpu')['step']
    for target in (last+12, last+24):
        if not improving or time.perf_counter()-started > a.hours*3600:
            break
        cp = train_steps(root, protocol, 'D_pair', target, config)
        fixed = root/('D_%06d.pth' % target)
        if not fixed.exists():
            shutil.copy2(cp, fixed)
        after = evaluate_group(root, fixed, protocol['validation'], 'ablation_full_D_%06d' % target, mode, a.jobs)
        promote(fixed, 'ablation_full_D_%06d' % target)
        value = criterion(after);history.append(dict(checkpoint=str(fixed), criterion=value))
        improving = value < best
        if improving:
            best = value
    save_json(host/'D_trial_done.json', dict(adopted=best < criterion(initial), full_nine_history=history,
        qualification='Validation only; final selection uses all formal nine-point candidates; no Teacher labels'))


if __name__ == '__main__':
    main()
