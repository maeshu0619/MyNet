"""v2対照実験・学習・九点検証・凍結Test。旧runへは追記しない。"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
from utils.bdrate.io import save_json, sha256
from experiments.route8.selfplay_v2.environment import Environment
from experiments.route8.selfplay_v2.learning import Learner, rollout, restore
from experiments.route8.rd import curves
from experiments.route8.evaluate import aggregate
from experiments.route8.selfplay_v2.io import replace_json

OLD = Path('/data/maejima/log/independent_experiments/route8_self_20261205_2120')
BASE = Path('/data/maejima/log/independent_experiments')


def setup(root):
    path = root/'protocol.json'
    if path.exists():
        d = json.loads(path.read_text())
        if d['schema'] != 'route8_self_v2':
            raise ValueError('旧run-rootは上書きしない')
        return d
    root.mkdir(parents=True, exist_ok=True)
    old = json.loads((OLD/'protocol.json').read_text())
    # Testは露出済みmanifest/reportと元42の訓練履歴から除外する。
    seen8, seen_paths = set(), set()
    for start in (Path('experiments'), BASE):
        for parent, dirs, files in os.walk(start):
            dirs[:] = [d for d in dirs if d not in ('frames', 'actual', 'actual_repaired', 'codec', 'cache',
                'source_snapshot', 'source_before', '__pycache__', 'features') and not d.startswith(('worker_', 'GT_worker_'))]
            for name in files:
                p = Path(parent)/name
                if p.suffix not in ('.json', '.txt', '.md') or p.stat().st_size > 2*1024**2:
                    continue
                if not any(s in name.lower() for s in ('split', 'manifest', 'protocol', 'report', 'analysis', 'test_inputs', 'registry')):
                    continue
                text = p.read_text(errors='ignore')
                seen8.update(re.findall(r'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}', text))
                seen_paths.update(re.findall(r'/data/maejima/data/ground/[^"\s]+\.ply', text))
    history = Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
    seen8.update(re.findall(r'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}', history.read_text()))
    for r in old['train']+old['validation']+old['test']:
        seen_paths.add(r['entry']['source']);seen8.add(Path(r['entry']['source']).stem)
    from experiments.route8.adapter import entry
    tests = [];data = Path('/data/maejima/data/ground')
    for ds, seq in [('8i', s) for s in ('longdress', 'loot', 'redandblack', 'soldier')]+[('MVUB', 'sarah'), ('UVG', 'FlowerWave')]:
        p = next(p for p in reversed(sorted((data/ds/seq).glob('*.ply'))) if str(p) not in seen_paths and p.stem not in seen8)
        e = entry(p, ds, seq, 'v2_test', 1023. if ds == '8i' else 511., 1.)
        tests.append(dict(entry=e, folder=str(root/'test_observations'/e['id']), reuse=None))
    d = dict(schema='route8_self_v2', created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        train=old['train'], validation=old['validation'], test=tests, initial=str(OLD/'best_trained_policy.pth'),
        controls_initial=old['initial'], reuse=[str(OLD)],
        config=dict(features='A', temperature=2., epsilon=.1, width=.01, max_actions=3,
                    kl_beta=1e-5, lr=1e-4, seed=938, paired=True, inference='merit'),
        selection='strict-valid nine-point mean D1/D2 worst; invalid diagnostic values are not averaged as formal BD',
        independence='manifest/report exposure audit and frozen split; same-series frame holdout, Native-pretraining independence not guaranteed',
        objectives='Actual physical bits + Original GT MPEG D1/D2 worst natural-log matched rate; no teacher imitation',
        equivalent_rule='identical executed edit, or observed identical ordered X2 and complete physical stream bytes only')
    save_json(path, d)
    save_json(root/'protected_reference.json', dict(old_frozen=str(OLD/'frozen.json'), old_protected=str(OLD/'protected.json'),
        entry_dispatch_exception='models/route8/entry.py only; explicit self / legacy preserve old dispatch'))
    return d


def evaluate_one(root, checkpoint, record, name, mode, limit=None, old=False):
    folder = root/'evaluations'/name/record['entry']['id'];folder.mkdir(parents=True, exist_ok=True)
    path = folder/'completed.json'
    if path.exists():
        d = json.loads(path.read_text())
        if d['checkpoint_sha256'] != sha256(checkpoint) or d.get('decision_mode') != mode:
            raise ValueError('評価条件が異なるcache')
        return d
    # 同じ重み・入力・規則の完了評価は、NativeだけでなくHost特徴計算も再利用する。
    wanted = record['entry']['voxels'] if limit is None else [record['entry']['voxels'][i] for i in limit]
    for previous in (root/'evaluations').glob('*/'+record['entry']['id']+'/completed.json'):
        d = json.loads(previous.read_text())
        if d.get('checkpoint_sha256') == sha256(checkpoint) and d.get('decision_mode') == mode and d['entry'] == record['entry']:
            if [r['voxel'] for r in d.get('rollouts', [])] == wanted:
                d = dict(d, reused_evaluation=str(previous), original_new_Actual_encodes=d.get('new_Actual_encodes', 0), new_Actual_encodes=0)
                save_json(path, d);return d
    if old:
        from experiments.route8.selfplay.run import evaluate_one as old_eval
        return old_eval(root, checkpoint, record, name)
    model, cp = restore(checkpoint);config = cp['config'];env = Environment(root/'actual'/record['entry']['id'], record, cp['protocol']['reuse'])
    results, records, roots_only = [], [], []
    try:
        for v in record['entry']['voxels']:
            if limit is not None and v not in [record['entry']['voxels'][i] for i in limit]:
                continue
            point = folder/('point_'+str(v)+'.json')
            if point.exists():
                r = json.loads(point.read_text())
            else:
                with torch.no_grad():
                    _, r = rollout(model, env, v, config, mode, paired=False)
                r['checkpoint_sha256'] = sha256(checkpoint);save_json(point, r)
            results.append(r['branches'][0]['final']);records.append(r)
            # Root状態の物理結果は観測されたroot行動から特定する。
            rr = dict(voxel_size=v, bits=r['root']['bits'], bpp=r['root']['bits']/record['entry']['points'],
                d1_psnr=r['root']['d1_psnr'], d2_psnr=r['root']['d2_psnr'])
            roots_only.append(rr)
        env.frame.prepare();base = env.frame.base
        d = dict(entry=record['entry'], checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            decision_mode=mode, baseline=base, methods=dict(V2_Network=results, V2_Root=roots_only),
            rollouts=records, BD={k: curves(base, rows) for k, rows in [('V2_Network', results), ('V2_Root', roots_only)]} if limit is None else {},
            diagnostic_three_points=limit is not None, new_Actual_encodes=env.actual_calls, cache_hits=env.hits)
        save_json(path, d);return d
    finally:
        env.close()


def evaluate_group(root, checkpoint, records, name, mode, jobs=3, limit=None):
    def invoke(i):
        p = root/'jobs';p.mkdir(exist_ok=True)
        command = [sys.executable, '-B', '-m', 'experiments.route8.selfplay_v2.run', '--run-root', str(root),
            '--stage', 'eval-one', '--checkpoint', str(checkpoint), '--group', name, '--mode', mode,
            '--role', 'test' if records == json.loads((root/'protocol.json').read_text())['test'] else 'validation', '--index', str(i)]
        if limit is not None:
            command += ['--three-points']
        with (p/(name+'_'+str(i)+'.txt')).open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=log, env=dict(os.environ, CUDA_VISIBLE_DEVICES='',
                OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(root/'tmp')))
        if result.returncode:
            raise RuntimeError('Actual評価失敗: '+str(p/(name+'_'+str(i)+'.txt')))
        return json.loads((root/'evaluations'/name/records[i]['entry']['id']/'completed.json').read_text())
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(invoke, range(len(records))))
    if limit is not None:
        values = [b['reward'] for d in results for r in d['rollouts'] for b in r['branches']]
        summary = dict(mean_reward=float(np.mean(values)), criterion=-float(np.mean(values)), diagnostic_not_BD=True)
    else:
        summary = aggregate(results)
    summary_path = root/'evaluations'/name/'summary.json'
    if not summary_path.exists():
        save_json(summary_path, summary)
    elif json.loads(summary_path.read_text()) != summary:
        raise ValueError('完了済み評価の集計が変化')
    return summary


def criterion(summary):
    by = {}
    for r in summary:
        if r['method'] != 'V2_Network' or r['interpolator'] != 'akima' or r['strict_legacy_status'] != 'ok':
            continue
        if r['BD_percent'] is None:
            continue
        by.setdefault(r['metric'], []).append((r['BD_percent'], r['frames']))
    if set(by) != {'d1', 'd2'}:
        return float('inf')
    return max(sum(v*n for v, n in a)/sum(n for _, n in a) for a in by.values())


def train_steps(root, protocol, name, target, config, encode_budget=None):
    folder = root/'training'/name;folder.mkdir(parents=True, exist_ok=True)
    learner = Learner(protocol['initial'], config)
    if (folder/'last.pth').exists():
        learner.resume(folder/'last.pth')
    envs = {};worker = None
    # フレーム×量子化条件を一巡する。小規模UVGの反復過多を避ける。
    schedule = [(i, j) for i in range(len(protocol['train'])) for j in range(9)]
    random.Random(config['seed']).shuffle(schedule)
    measured = sum(json.loads(s)['metric']['new_Actual_encodes'] for s in (folder/'history.jsonl').read_text().splitlines()) if (folder/'history.jsonl').exists() else 0
    try:
        while learner.step < target and (encode_budget is None or measured < encode_budget):
            i, j = schedule[learner.step % len(schedule)];record = protocol['train'][i]
            e = record['entry'];started = time.perf_counter()
            if e['id'] not in envs:
                envs[e['id']] = Environment(root/'actual'/e['id'], record, protocol['reuse'])
            env = envs[e['id']]
            if worker is not None:
                env.worker = worker
            before = env.actual_calls
            runs = [rollout(learner.model, env, e['voxels'][j], learner.config, paired=learner.config['paired'])
                    for _ in range(2 if learner.config.get('independent_roots', False) else 1)]
            metric = learner.update(runs);metric.update(seconds=time.perf_counter()-started,
                new_Actual_encodes=env.actual_calls-before, cache_hits=env.hits)
            measured += metric['new_Actual_encodes']
            if worker is None and env.worker is not None:
                worker = env.worker
            with (folder/'history.jsonl').open('a') as f:
                record = dict(metric=metric, rollout=runs[0][1])
                if len(runs) == 2:
                    record['replicated_rollouts'] = [r[1] for r in runs]
                f.write(json.dumps(record)+'\n')
            learner.save(folder/'last.pth', protocol)
            learner.save(folder/('step_%06d.pth' % learner.step), protocol)
            print('V2_UPDATE', name, json.dumps(metric), flush=True)
    finally:
        for env in envs.values():
            env.frame.close()
        if worker is not None:
            worker.close()
    return folder/'last.pth'


def train(root, protocol, jobs, hours, max_updates=128):
    if (root/'training_done.json').exists():
        return
    if (root/'frozen.json').exists():
        raise ValueError('Test凍結後の再学習は禁止')
    started = time.perf_counter();deadline = started+hours*3600
    config = copy.deepcopy(protocol['config'])
    initial = root/'initial.pth'
    if not initial.exists():
        Learner(protocol['initial'], config).save(initial, protocol)
    # 最初に3点診断で推論規則だけを比較し、全9点の固定検証で確認する。
    screen = root/'screen_selection.json'
    if screen.exists():
        screen_data = json.loads(screen.read_text());mode = screen_data['mode']
    else:
        checks = {mode: evaluate_group(root, initial, protocol['validation'], 'screen_'+mode, mode, jobs, [2, 4, 7])
                  for mode in ('hierarchical', 'joint', 'merit')}
        finalists = sorted(checks, key=lambda m: checks[m]['criterion'])[:2]
        full = {m: evaluate_group(root, initial, protocol['validation'], 'screen_full_'+m, m, jobs) for m in finalists}
        mode = min(full, key=lambda m: criterion(full[m]))
        save_json(screen, dict(mode=mode, checks=checks, full_nine=full,
            scope='three-point screen followed by full-nine Actual Validation of top two; strict-valid primary'))
    config['inference'] = mode
    initial_summary = evaluate_group(root, initial, protocol['validation'], 'initial_'+mode, mode, jobs)
    best_value = criterion(initial_summary);best = initial
    # A/B/Cは同じ初期重み・新規Actual符号化予算で比較。1Plan分の超過は実数を記録する。
    experiments = [('A_single', 'A', False), ('A_pair', 'A', True), ('B_pair', 'B', True), ('C_pair', 'C', True), ('A_pair_quota', 'A', True)]
    compare = root/'ablation_selection.json'
    if compare.exists():
        ab = json.loads(compare.read_text())
    else:
        outcomes = []
        for name, feat, paired in experiments:
            cfg = dict(config, features=feat, paired=paired)
            if name == 'A_pair_quota':
                cfg['fine_quota'] = 2
            cp = train_steps(root, protocol, name, 16, cfg, encode_budget=12)
            fixed = root/(name+'.pth')
            if not fixed.exists():
                shutil.copy2(cp, fixed)
            summary = evaluate_group(root, fixed, protocol['validation'], 'ablation_'+name, mode, jobs, [2, 4, 7])
            logs = [json.loads(s)['metric'] for s in (root/'training'/name/'history.jsonl').read_text().splitlines()]
            outcomes.append(dict(name=name, config=cfg, checkpoint=str(fixed), diagnostic=summary,
                updates=len(logs), new_encodes=sum(r['new_Actual_encodes'] for r in logs), seconds=sum(r['seconds'] for r in logs)))
        # 基本特徴Aの対照と、最良の疎特徴案を全9点で比較してから採否を決める。
        baseline = min(outcomes[:2], key=lambda x: x['diagnostic']['criterion'])
        sparse = min(outcomes[2:4], key=lambda x: x['diagnostic']['criterion'])
        quota = outcomes[4]
        for candidate in (baseline, sparse, quota):
            summary = evaluate_group(root, Path(candidate['checkpoint']), protocol['validation'], 'ablation_full_'+candidate['name'], mode, jobs)
            candidate['nine_point_criterion'] = criterion(summary)
        chosen = min((baseline, sparse, quota), key=lambda c: c['nine_point_criterion'])
        ab = dict(selected=chosen, outcomes=outcomes, qualification='fixed Actual encoding budget screen; A baseline versus sparse finalist on all nine points')
        save_json(compare, ab)
    config = ab['selected']['config'];name = ab['selected']['name']
    selection = root/'selection.json'
    if selection.exists():
        prior = json.loads(selection.read_text());best = Path(prior['checkpoint']);best_value = prior['criterion'];latest = prior['latest_updates'];stale = prior['stale']
    else:
        latest = torch.load(ab['selected']['checkpoint'], map_location='cpu')['step'];stale = 0
    trained = []
    for target in range(max(12, latest+12), max_updates+1, 12):
        if time.perf_counter() > deadline:
            break
        cp = train_steps(root, protocol, name, target, config)
        fixed = root/('candidate_%06d.pth' % target)
        if not fixed.exists():
            shutil.copy2(cp, fixed)
        summary = evaluate_group(root, fixed, protocol['validation'], 'update_%06d' % target, mode, jobs)
        value = criterion(summary);trained.append(dict(checkpoint=str(fixed), criterion=value, updates=target))
        improved = value < best_value
        if improved:
            best = fixed;best_value = value;stale = 0
        else:
            stale += 1
        replace_json(selection, dict(checkpoint=str(best), criterion=best_value, latest_updates=target, stale=stale,
            latest_criterion=value, mode=mode, features=config['features'], paired=config['paired']))
        print('V2_VALIDATION', target, value, best_value, flush=True)
        # 不確実性と改善傾向が揃う時だけ局所探索を狭める。広域探索は残す。
        hist = [json.loads(s)['metric'] for s in (root/'training'/name/'history.jsonl').read_text().splitlines()][-12:]
        if improved and np.mean([h['improvement_fraction'] for h in hist]) > .4 and np.std([h['reward'] for h in hist]) < .015:
            config.update(temperature=max(1.2, config['temperature']*.95), epsilon=max(.05, config['epsilon']*.95), width=max(.003, config['width']*.9))
            learner = Learner(protocol['initial'], config);learner.resume(cp);learner.config.update(config);learner.save(cp, protocol)
        if stale >= 2:
            break
    # 学習済み候補を種モデルと区別して選ぶ。初期超えの有無は隠さない。
    candidates = []
    for p in (root/'evaluations').glob('update_*/summary.json'):
        step = int(p.parent.name.split('_')[1]);candidates.append(dict(checkpoint=str(root/('candidate_%06d.pth' % step)),
            criterion=criterion(json.loads(p.read_text())), updates=step))
    if not candidates:
        chosen = ab['selected'];cp = Path(chosen['checkpoint']);summary = evaluate_group(root, cp, protocol['validation'], 'short_trained', mode, jobs)
        candidates.append(dict(checkpoint=str(cp), criterion=criterion(summary), updates=torch.load(cp, map_location='cpu')['step']))
    trained_best = min(candidates, key=lambda x: x['criterion'])
    for source, destination in [(best, root/'best_policy.pth'), (Path(trained_best['checkpoint']), root/'best_trained_policy.pth')]:
        if not destination.exists():
            shutil.copy2(source, destination)
    save_json(root/'trained_selection.json', dict(best=trained_best, seed_criterion=criterion(initial_summary),
        beats_seed=trained_best['criterion'] < criterion(initial_summary), mode=mode, candidates=candidates))
    save_json(root/'training_done.json', dict(elapsed_seconds=time.perf_counter()-started,
        reason='time budget' if time.perf_counter() > deadline else 'stagnation or update guard', selection=trained_best))


def finalize_selection(root, protocol, jobs):
    path = root/'final_selection.json'
    if path.exists():
        return json.loads(path.read_text())
    original = json.loads((root/'trained_selection.json').read_text());candidates = []
    # 本訓練より前の短期比較で良かった重みも失わない。全九点評価済みだけを比較。
    for p in (root/'evaluations').glob('*/summary.json'):
        name = p.parent.name
        if name.startswith('update_'):
            cp = root/('candidate_'+name.split('_')[1]+'.pth')
        elif name.startswith('ablation_full_'):
            cp = root/(name[len('ablation_full_'):]+'.pth')
        elif name == 'short_trained':
            cp = Path(json.loads((root/'ablation_selection.json').read_text())['selected']['checkpoint'])
        else:
            continue
        payload = torch.load(cp, map_location='cpu')
        if payload['step'] <= 0:
            continue
        candidates.append(dict(checkpoint=str(cp), updates=payload['step'], config=payload['config'],
            criterion=criterion(json.loads(p.read_text())), validation=str(p)))
    if not candidates:
        raise RuntimeError('更新済み・全9点Validation済みモデルがない')
    # 学習によって分布が変わるため、最終候補では推論規則もValidationで再比較する。
    # Testはまだ一度も観測していない。既存Testで方式を調整しない。
    finalists = sorted(candidates, key=lambda c: (c['criterion'], c['updates']))[:2]
    mode_candidates = []
    for n, candidate in enumerate(finalists):
        for mode in ('hierarchical', 'joint', 'merit', 'root_hier_follow_joint'):
            summary = evaluate_group(root, Path(candidate['checkpoint']), protocol['validation'],
                'final_val_'+str(n)+'_'+mode, mode, jobs)
            mode_candidates.append(dict(candidate, mode=mode, criterion=criterion(summary),
                selection_validation=str(root/'evaluations'/('final_val_'+str(n)+'_'+mode)/'summary.json')))
    best = min(mode_candidates, key=lambda c: (c['criterion'], c['updates']))
    output = root/'final_trained_policy.pth'
    if not output.exists():
        payload = torch.load(best['checkpoint'], map_location='cpu')
        payload['config']['inference'] = best['mode']
        torch.save(payload, output)
    d = dict(best=best, output=str(output), candidates=candidates, mode_candidates=mode_candidates, mode=best['mode'],
        seed_criterion=original['seed_criterion'], beats_seed=best['criterion'] < original['seed_criterion'],
        rule='all trained checkpoints with frozen nine-point Validation, before any new Test')
    save_json(path, d);return d


def test(root, protocol, jobs):
    selection = finalize_selection(root, protocol, jobs);mode = selection['mode'];checkpoint = Path(selection['output'])
    frozen = root/'frozen.json'
    if not frozen.exists():
        paths = list(Path('experiments/route8/selfplay_v2').glob('*.py'))+[Path('models/route8/self_v2.py'),
            Path('experiments/route8/selfplay_v2/METHOD_MATH.md'), Path('models/route8/entry.py'), checkpoint, root/'initial.pth',
            root/'protocol.json', root/'trained_selection.json', root/'final_selection.json', root/'screen_selection.json', root/'ablation_selection.json']
        save_json(frozen, dict(sha256={str(p): sha256(p) for p in paths}, rule='no retuning after new Test'))
    for p, expected in json.loads(frozen.read_text())['sha256'].items():
        if sha256(p) != expected:
            raise ValueError('Test凍結違反: '+p)
    # 重み・候補・選択規則を固定した後にのみTestのCodec観測を作る。
    def isolated(stage, index):
        logs = root/'jobs';logs.mkdir(exist_ok=True)
        cmd = [sys.executable, '-B', '-m', 'experiments.route8.selfplay_v2.run', '--run-root', str(root),
               '--stage', stage, '--index', str(index)]
        with (logs/(stage+'_'+str(index)+'.txt')).open('a') as handle:
            result = subprocess.run(cmd, stdout=handle, stderr=handle, env=dict(os.environ,
                CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', TMPDIR=str(root/'tmp')))
        if result.returncode:
            raise RuntimeError('最終比較失敗: '+stage+' '+str(index))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda i: isolated('prepare-test', i), range(len(protocol['test']))))
    evaluate_group(root, checkpoint, protocol['test'], 'test', mode, jobs)
    # 行動空間変更とActual更新の効果を分離する、Test前に定義した固定対照。
    evaluate_group(root, root/'initial.pth', protocol['test'], 'seed_test', mode, jobs)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda i: isolated('old-eval-one', i), range(len(protocol['test']))))
    previous = [json.loads((root/'evaluations/old_self_test'/r['entry']['id']/'completed.json').read_text()) for r in protocol['test']]
    path = root/'evaluations/old_self_test/summary.json'
    if not path.exists():
        save_json(path, aggregate(previous))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda i: isolated('control-one', i), range(len(protocol['test']))))
    results = [json.loads((root/'controls'/r['entry']['id']/'completed.json').read_text()) for r in protocol['test']]
    if not (root/'controls/summary.json').exists():
        save_json(root/'controls/summary.json', aggregate(results))


def main():
    p = argparse.ArgumentParser();p.add_argument('--test_route', default='8');p.add_argument('--run-root', type=Path)
    p.add_argument('--stage', choices=['all', 'setup', 'train', 'test', 'report', 'status', 'eval-one', 'prepare-test', 'control-one', 'old-eval-one'], default='all')
    p.add_argument('--jobs', type=int, default=3);p.add_argument('--hours', type=float, default=2.)
    p.add_argument('--max-updates', type=int, default=128);p.add_argument('--checkpoint', type=Path)
    p.add_argument('--group');p.add_argument('--mode', default='merit');p.add_argument('--role', default='validation')
    p.add_argument('--index', type=int);p.add_argument('--three-points', action='store_true');a = p.parse_args()
    root = a.run_root or BASE/('route8_v2_'+datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S'))
    (root/'tmp').mkdir(parents=True, exist_ok=True);os.environ['TMPDIR'] = str(root/'tmp');os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    protocol = setup(root)
    if a.stage == 'prepare-test':
        from experiments.route8.selfplay.run import prepare_test
        prepare_test(root, protocol['test'][a.index]);return
    if a.stage == 'old-eval-one':
        from experiments.route8.selfplay.run import evaluate_one as old_eval
        old_eval(root, OLD/'best_trained_policy.pth', protocol['test'][a.index], 'old_self_test');return
    if a.stage == 'control-one':
        from experiments.route8.evaluate import evaluate_frame
        r = protocol['test'][a.index]
        evaluate_frame(root, r, protocol['controls_initial'], root/'controls'/r['entry']['id'], True, 2);return
    if a.stage == 'eval-one':
        evaluate_one(root, a.checkpoint, protocol[a.role][a.index], a.group, a.mode, [2, 4, 7] if a.three_points else None);return
    if a.stage == 'status':
        print(json.dumps(dict(root=str(root), trained=(root/'training_done.json').exists(), frozen=(root/'frozen.json').exists())));return
    if a.stage in ('all', 'train'):
        train(root, protocol, a.jobs, a.hours, a.max_updates)
    if a.stage in ('all', 'test'):
        test(root, protocol, a.jobs)
    if a.stage in ('all', 'report'):
        from experiments.route8.selfplay_v2.report import report
        report(root)


if __name__ == '__main__':
    main()
