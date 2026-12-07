"""準備の正常終了を待ち、単体テスト済みの限定訓練と報告を実行する。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil


def alive(pid):
    try:return (Path('/proc')/str(pid)/'stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prepare-pid',type=int,required=True);p.add_argument('--hours',type=float,default=4.)
    p.add_argument('--jobs',type=int,default=3);p.add_argument('--after-comparison',action='store_true');a=p.parse_args()
    while alive(a.prepare_pid):time.sleep(10)
    if not (a.root/'prepared.json').exists():raise RuntimeError('観測準備が異常終了。学習しない')
    if a.after_comparison:
        if not (a.root/'report/audit.json').exists():raise RuntimeError('初期比較と報告が正常完了していない')
        if not (a.root/'report_initial').exists():shutil.copytree(a.root/'report',a.root/'report_initial')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(a.root/'tmp'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    for stage in (('local-compare','report') if a.after_comparison else ('train','report')):
        cmd=[sys.executable,'-B','-m','experiments.route8.selfplay_stable.run','--run-root',str(a.root),
            '--stage',stage,'--updates','8','--actual-budget','48','--hours',str(a.hours),'--jobs',str(a.jobs)]
        print('STABLE_STAGE',stage,flush=True)
        r=subprocess.run(cmd,env=env)
        if r.returncode:raise RuntimeError('処理失敗: '+stage)
    print('STABLE_COMPLETE',a.root/'report/REPORT.md',flush=True)


if __name__=='__main__':main()
