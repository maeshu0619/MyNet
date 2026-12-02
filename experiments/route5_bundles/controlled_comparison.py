"""自分の1 Plan実験を64更新で区切り、等Actual予算の条件付き比較を続ける。"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--single',type=Path,required=True);p.add_argument('--pid',type=int,required=True)
    p.add_argument('--conditional',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    target=args.single/'validation_000064/summary.json'
    while not target.is_file():
        if not Path('/proc/%d'%args.pid).exists():raise RuntimeError('64更新前に1 Plan実験が停止')
        time.sleep(.5)
    # 保存済みValidation JSONが完成したことを確認してから、自分のprocessだけを停止。
    while True:
        try:json.loads(target.read_text());break
        except ValueError:time.sleep(.05)
    command=Path('/proc/%d/cmdline'%args.pid).read_bytes()
    if str(args.single).encode()not in command or b'train.py'not in command:raise RuntimeError('停止対象process不一致')
    save_json(args.single/'planned_stop.json',dict(reason='64更新対32更新の等Actual予算比較へ計算枠を再配分。数値エラーによる停止ではない。',
        checkpoint=str(args.single/'checkpoint_000064.pth'),maximum_total_main_updates=128))
    os.kill(args.pid,signal.SIGINT)
    while Path('/proc/%d'%args.pid).exists():
        if Path('/proc/%d/stat'%args.pid).read_text().split()[2]=='Z':break
        time.sleep(.5)
    from utils.bdrate.route5_x2_actual import X2ActualCodec
    from utils.bdrate.route5_actual import default_settings
    records=[json.loads(s)for s in(args.single/'steps.jsonl').read_text().splitlines()if json.loads(s)['step']<=64]
    controls=[];codec=X2ActualCodec(args.output/'identity_worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    try:
        import torch
        source_args=json.loads((args.single/'config.json').read_text())['arguments']
        roots=[args.single/'frames']+[Path(p)for p in source_args['route5_reuse_frames']]
        for row in records:
            for view,v in enumerate(row['views']):
                if v['Actual_encodes']:continue
                import hashlib
                stem=hashlib.sha256(str(Path(v['source']).resolve()).encode()).hexdigest()+'.pth'
                cache=next(p/stem for p in roots if(p/stem).is_file());frame=torch.load(cache,map_location='cpu')
                start=time.perf_counter();actual=codec.encode(frame['grid'],args.output/('identity_%03d_%d'%(row['step'],view)),decode=False)
                if actual['bits']!=v['GT_bits']:raise RuntimeError('Keep対照のbitsが再現しない')
                controls.append(dict(step=row['step'],bits=actual['bits'],seconds=time.perf_counter()-start,Actual_encodes=1))
    finally:codec.close()
    actual=sum(v['Actual_encodes']for r in records for v in r['views'])+len(controls)
    if actual!=64:raise RuntimeError('Single側の等Actual予算が不一致')
    save_json(args.output/'single_identity_controls.json',dict(controls=controls,Actual_training_and_identity_encodes=actual,
        note='学習時に再利用したKeepを物理再符号化で照合。追加更新も過去教師の流用も行わない。'))
    command=[sys.executable,'-B','train.py','--test_route','5','--route5-design','bundles','--route5-mode','train',
        '--route5-method','conditional','--route5-native-coverage','--route5-force-encode','--route5-pool-size','8','--route5-steps','32',
        '--route5-output',str(args.conditional),'--route5-reuse-frames',str(args.single/'frames')]+source_args['route5_reuse_frames']
    with(args.output/'conditional.stdout.txt').open('x')as log:
        result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('条件付き比較の訓練が失敗')
    save_json(args.output/'completed.json',dict(single_steps=64,conditional_steps=32,Actual_budget_each=64,total_main_updates=96))


if __name__=='__main__':main()
