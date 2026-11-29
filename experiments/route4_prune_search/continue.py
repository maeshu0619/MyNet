"""Continue only this independent study after its screening stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    while not (a.root/'screen_completed.json').exists():time.sleep(10)
    for stage in ('positions','test','report'):
        if (a.root/(stage+'_completed.json')).exists():continue
        tag=stage+'_attempt'+str(time.time_ns());command=[sys.executable,'-B',str(Path(__file__).with_name('runner.py')),
            '--output',str(a.root),'--stage',stage,'--resume']
        print('START',stage,flush=True)
        with (a.root.parent/(tag+'.stdout.txt')).open('x')as out,(a.root.parent/(tag+'.stderr.txt')).open('x')as err:
            result=subprocess.run(command,stdout=out,stderr=err,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
        if result.returncode:raise RuntimeError('Independent stage failed; inspect preserved logs: '+tag)
        print('DONE',stage,flush=True)


if __name__=='__main__':main()
