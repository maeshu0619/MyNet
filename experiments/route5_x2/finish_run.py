"""指定した自分の訓練終了後にだけ、凍結評価と集計を順に実行する。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--pid',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--old-plans',type=Path,required=True)
    p.add_argument('--metric-cache',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    while Path('/proc/%d'%args.pid).exists():
        if Path('/proc/%d/stat'%args.pid).read_text().split()[2]=='Z':break
        time.sleep(5)
    complete=args.run/'completed.json'
    if not complete.is_file()or json.loads(complete.read_text())['steps']<128:raise RuntimeError('128更新が完了していないため最終評価を開始しない')
    commands=[('best_sample',['audit_best_sample.py','--run',str(args.run),'--output',str(args.output/'best_sample')]),
        ('rd',['evaluate_rd.py','--run',str(args.run),'--output',str(args.output/'rd'),'--old-route4',
            '--old-plans',str(args.old_plans),'--metric-cache',str(args.metric_cache)]),
        ('report',['summarize.py','--run',str(args.run),'--rd',str(args.output/'rd'),'--output',str(args.output/'report')])]
    for name,command in commands:
        started=time.perf_counter();print('START',name,flush=True)
        with(args.output/(name+'.stdout.txt')).open('x')as log:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).parent/command[0])]+command[1:],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            save_json(args.output/'failure.json',dict(stage=name,exit_code=result.returncode));raise RuntimeError('評価失敗: '+name)
        print('COMPLETED',name,'seconds',time.perf_counter()-started,flush=True)
    save_json(args.output/'completed.json',dict(training_optimizer_steps=json.loads(complete.read_text())['steps'],
        representative_voxels=[1.,1.5,2.],BD_rate_measured=False,performance_target_qualified=False))


if __name__=='__main__':main()
