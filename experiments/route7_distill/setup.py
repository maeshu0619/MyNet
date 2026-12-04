"""品質値を参照せず分割を固定し、既存ソースの保護hashを保存する。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.bdrate.io import save_json, sha256


def setup(output):
    output.mkdir(parents=True, exist_ok=False)
    names = re.compile(rb'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}')
    seen = set(); records = 0
    excluded = {'frames', 'codec', 'streams', 'source_snapshot', 'source_before',
                'source_after', 'cache', '__pycache__', 'outputs', 'worker', 'inference'}
    roots = [ROOT/'experiments', ROOT/'reports', Path('/data/maejima/log/independent_experiments')]
    roots += list(Path('/data/maejima/log').glob('2026*/MyNetwork_test_BDrate'))
    for root in roots:
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in excluded]
            for name in files:
                p = Path(current)/name
                if p.suffix not in {'.json', '.jsonl', '.txt', '.md', '.csv', '.log'}: continue
                try:
                    if p.stat().st_size > 4*1024**2: continue
                    seen.update(x.decode() for x in names.findall(p.read_bytes())); records += 1
                except OSError: pass
    old = Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
    seen.update(Path(p).stem for s in json.loads(old.read_text())['sequences'] for p in s['files'])
    # 前回Testは明示的に排除し、小規模記録走査の除外dirにも依存しない。
    seen.update(['longdress_vox10_1308', 'loot_vox10_1257', 'redandblack_vox10_1707',
                 'soldier_vox10_0793', 'longdress_vox10_1343', 'loot_vox10_1292',
                 'redandblack_vox10_1742', 'soldier_vox10_0828'])
    split = {'train': [], 'validation': [], 'test': []}
    def record(p): return dict(source=str(p), sha256=sha256(p), frame=p.stem)
    for seq in ('longdress', 'loot', 'redandblack', 'soldier'):
        files = sorted((Path('/data/maejima/data/ground/8i')/seq).glob('*.ply'))
        unused = [p for p in files[len(files)//4:] if p.stem not in seen]
        if len(unused) < 3: raise RuntimeError('未露出frameが不足: '+seq)
        for p in (unused[0], unused[len(unused)//2]):
            split['train'].append(record(p)); seen.add(p.stem)
        p = next(p for p in reversed(unused) if p.stem not in seen)
        split['test'].append(record(p)); seen.add(p.stem)
    for seq, frame in [('longdress',1151), ('loot',1100)]:
        split['validation'].append(record(Path('/data/maejima/data/ground/8i')/seq/(seq+'_vox10_'+str(frame)+'.ply')))
    protected = subprocess.check_output(['git','ls-files'], cwd=ROOT, text=True).splitlines()
    protected += [str(p.relative_to(ROOT)) for p in (ROOT/'experiments/native_rd_search').rglob('*') if p.is_file()]
    save_json(output/'protected_before.json', {p:sha256(ROOT/p) for p in protected if (ROOT/p).is_file()})
    save_json(output/'split.json', dict(schema='route7_split_v1', splits=split,
        created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        records_scanned=records, previous_frame_names_excluded=len(seen),
        rule='品質未参照。各系列の1/4以降の未出現frameの先頭/中間をTrain、最後をTest。Valは旧2frameを維持。',
        limitations='小規模記録監査。同系列frame holdout。全利用歴/Native事前学習まで非露出を証明しない。',
        train_teacher_sources='新Train8frameだけ。旧Test/Val教師の混入を禁止。'))
    save_json(output/'state.json', dict(stage='split_frozen', git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    print(json.dumps(split), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    setup(p.parse_args().output)
