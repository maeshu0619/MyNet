"""Continue append-only stages after a pilot, preserving every failed attempt."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--wait-pid',type=int)
    args=p.parse_args()
    root=args.root.resolve()
    while not (root/'pilot_completed.json').exists():
        if args.wait_pid:
            try:os.kill(args.wait_pid,0)
            except ProcessLookupError:raise RuntimeError('Pilot stopped before completion; inspect its error journal')
        time.sleep(10)
    for stage in ('select','test','report'):
        if (root/(stage+'_completed.json')).exists():continue
        suffix=stage+'_attempt'+str(time.time_ns())
        out=root.parent/(suffix+'.stdout.txt');err=root.parent/(suffix+'.stderr.txt')
        command=[sys.executable,'-B',str(Path(__file__).with_name('runner.py')),'--output',str(root),'--stage',stage,'--resume']
        with (root.parent/(suffix+'.command.json')).open('x') as f:json.dump(command,f,indent=2)
        print('START',stage,'stdout',out,'stderr',err,flush=True)
        with out.open('x') as stdout,err.open('x') as stderr:
            result=subprocess.run(command,stdout=stdout,stderr=stderr,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
        if result.returncode:raise RuntimeError('Stage %s failed, exit=%d; see %s'%(stage,result.returncode,err))
        print('DONE',stage,flush=True)


if __name__=='__main__':main()
