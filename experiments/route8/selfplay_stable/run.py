"""新規Train/Validationの準備と、限定比較実験の独立入口。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from utils.bdrate.io import save_json, sha256

BASE = Path('/data/maejima/log/independent_experiments')
INITIAL = BASE/'route8_self_20261205_2120/best_trained_policy.pth'


def setup(root):
    path = root/'protocol.json'
    if path.exists():
        d = json.loads(path.read_text())
        if d['schema'] != 'route8_self_stable':
            raise ValueError('既存の別経路へ追記しない')
        protect(root)
        return d
    root.mkdir(parents=True, exist_ok=True)
    seen = set();pattern = re.compile(r'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}')
    for base in (Path('experiments'), BASE):
        for parent, dirs, files in os.walk(base):
            dirs[:] = [n for n in dirs if n not in ('frames', 'actual', 'actual_repaired', 'cache', 'codec',
                'test_observations', 'observations', '__pycache__', 'final_source') and not n.startswith(
                ('source_', 'worker_', 'GT_worker_', 'decoder_', 'benchmark'))]
            for name in files:
                p = Path(parent)/name
                if p.suffix not in ('.json', '.txt', '.md') or p.stat().st_size > 2*1024**2:
                    continue
                if not any(s in name.lower() for s in ('protocol', 'manifest', 'registry', 'report',
                    'analysis', 'split', 'test_inputs', 'training_frames')):
                    continue
                seen.update(pattern.findall(p.read_text(errors='ignore')))
    original = Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
    seen.update(pattern.findall(original.read_text()))
    from experiments.route8.adapter import entry
    train, val = [], []
    for seq in ('longdress', 'loot', 'redandblack', 'soldier'):
        files = sorted((Path('/data/maejima/data/ground/8i')/seq).glob('*.ply'))
        available = [(i, p) for i, p in enumerate(files) if p.stem not in seen]
        if len(available) < 2:
            raise ValueError('未露出のフレーム不足: '+seq)
        i, first = min(available, key=lambda z: abs(z[0]-.25*len(files)))
        candidates = [(j, p) for j, p in available if abs(j-i) >= 30]
        if not candidates:
            raise ValueError('Train/Validationの間隔不足: '+seq)
        _, second = min(candidates, key=lambda z: abs(z[0]-.65*len(files)))
        for role, source, target in [('train', first, train), ('validation', second, val)]:
            e = entry(source, '8i', seq, 'stable_'+role, 1023., 1.)
            target.append(dict(entry=e, folder=str(root/'observations'/e['id']), reuse=None))
    d = dict(schema='route8_self_stable', created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        initial=str(INITIAL), initial_sha256=sha256(INITIAL), train=train, validation=val, test=[],
        split_rule='unused manifest/report frame names; fixed 25/65 percent positions; >=30 frame gap; no quality selection',
        limitations='same four known sequences; no new object or Native-pretraining independence claim',
        codec='AE0/SR2; Original GT MPEG D1/D2; physical main + 73byte side; original GT denominator',
        target=dict(A='both strict nine-point Validation BD better than frozen v1 on the same inputs',
                    B='both D1/D2 <= -5 percent; Validation is not independent Test'))
    save_json(path, d)
    protect(root)
    return d


def protect(root):
    if (root/'protected.json').exists():
        return
    protected = {}
    for directory in ('models', 'experiments/route8/selfplay', 'experiments/route8/selfplay_v2',
                      'experiments/native_rd_search', 'experiments/route7_distill'):
        for p in Path(directory).rglob('*.py'):
            if p.is_file():
                protected[str(p)] = sha256(p)
    protected['train.py'] = sha256('train.py');protected[str(INITIAL)] = sha256(INITIAL)
    # 旧成果物・Native重みも既存の監査対象から引き継いで保護する。
    old = BASE/'route8_self_20261205_2120/protected.json'
    for name in json.loads(old.read_text()):
        if Path(name).is_file():
            protected[name] = sha256(name)
    save_json(root/'protected.json', protected)


def prepare_one(root, record):
    from experiments.route8.frame import Frame
    frame = Frame(record['folder'], record['entry'])
    try:
        for v in record['entry']['voxels']:
            frame.inputs(v)
    finally:
        frame.close()
    save_json(Path(record['folder'])/'stable_ready.json', dict(source_sha256=record['entry']['source_sha256'],
        nine_conditions=True, Teacher_search=False))


def main():
    p = argparse.ArgumentParser();p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--stage', choices=['setup', 'prepare', 'prepare-one', 'train', 'local-compare', 'extend', 'eval-one', 'report', 'status', 'all'], default='all')
    p.add_argument('--jobs', type=int, default=3);p.add_argument('--index', type=int)
    p.add_argument('--checkpoint', type=Path);p.add_argument('--group');p.add_argument('--updates', type=int, default=6)
    p.add_argument('--actual-budget', type=int, default=36);p.add_argument('--hours', type=float, default=3.)
    for key in ('lr','temperature','epsilon','beta','root-step-kl','root-anchor-kl'):
        p.add_argument('--'+key,type=float)
    a = p.parse_args();root = a.run_root
    if (root/'manifest.json').exists() or ((root/'protocol.json').exists()
        and json.loads((root/'protocol.json').read_text()).get('schema')!='route8_self_stable'):
        raise ValueError('旧run-rootへの書き込みは禁止')
    (root/'tmp').mkdir(parents=True, exist_ok=True);os.environ['TMPDIR'] = str(root/'tmp')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '');protocol = setup(root)
    if a.stage=='setup':
        print(json.dumps(protocol, ensure_ascii=False));return
    if a.stage=='status':
        print(json.dumps(dict(prepared=len(list((root/'observations').glob('*/stable_ready.json'))),
            completed=(root/'comparison_done.json').exists())));return
    records = protocol['train']+protocol['validation']
    if a.stage=='prepare-one':
        record = records[a.index]
        if not (Path(record['folder'])/'stable_ready.json').exists():
            prepare_one(root, record)
        return
    if a.stage in ('prepare', 'all'):
        def invoke(index):
            logs = root/'jobs';logs.mkdir(exist_ok=True)
            with (logs/('prepare_'+str(index)+'.txt')).open('a') as log:
                cmd = [sys.executable, '-B', '-m', __package__+'.run', '--run-root', str(root),
                    '--stage', 'prepare-one', '--index', str(index)]
                r = subprocess.run(cmd, stdout=log, stderr=log, env=dict(os.environ,
                    OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', CUDA_VISIBLE_DEVICES=''))
            if r.returncode:
                raise RuntimeError('入力準備失敗: '+str(index))
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(invoke, range(len(records))))
        if not (root/'prepared.json').exists():
            save_json(root/'prepared.json', dict(frames=len(records), conditions=9))
    if a.stage=='eval-one':
        from .experiment import evaluate_one
        evaluate_one(root, a.checkpoint, protocol['validation'][a.index], a.group);return
    if a.stage in ('train', 'all'):
        if not (root/'tests_passed.json').exists():
            with (root/'automatic_unit_tests.txt').open('a') as log:
                result=subprocess.run([sys.executable,'-B','-m','unittest','-v',__package__+'.tests'],stdout=log,stderr=log)
            if result.returncode:raise RuntimeError('単体テスト不合格。学習しない')
            save_json(root/'tests_passed.json',dict(passed=True,log=str(root/'automatic_unit_tests.txt')))
        from .experiment import compare
        hyper={key:getattr(a,key) for key in ('lr','temperature','epsilon','beta','root_step_kl','root_anchor_kl')}
        compare(root, protocol, a.jobs, a.updates, a.actual_budget, a.hours,hyper)
    if a.stage=='extend':
        from .experiment import extend
        extend(root,protocol,a.jobs,a.updates,a.actual_budget)
    if a.stage=='local-compare':
        from .experiment import local_guard_comparison
        local_guard_comparison(root,protocol,a.jobs,a.updates,a.actual_budget)
    if a.stage in ('report', 'all'):
        from .report import report
        report(root)


if __name__=='__main__':
    main()
