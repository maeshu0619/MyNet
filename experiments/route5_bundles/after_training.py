"""等Actual対照終了後に凍結したSingle checkpointだけを実復号評価する。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--comparison',type=Path,required=True);p.add_argument('--single',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    protocol=a.comparison/'post_training_protocol.json'
    if protocol.exists():raise FileExistsError(protocol)
    save_json(protocol,dict(run=str(a.single),checkpoint='checkpoint_000064.pth',candidates=4,
        choice='pilotでSingleを選択。greedy ValidationはKeepのため性能採用ではなく診断。Testを見て方式を切り替えない。',
        gate='evaluate.pyの事前Validation gate。不成立なら全域BD-rate探索へ拡張しない。'))
    while not(a.comparison/'completed.json').is_file():time.sleep(5)
    with(a.comparison/'evaluation.stdout.txt').open('x')as log:
        result=subprocess.run([sys.executable,'-B','experiments/route5_bundles/evaluate.py',
            '--run',str(a.single),'--output',str(a.output),'--candidates','4'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('実復号評価に失敗。stdoutを確認')


if __name__=='__main__':main()
