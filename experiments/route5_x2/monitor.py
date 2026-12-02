"""自分の実験processを読み取り監視する。停止・設定変更はしない。"""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x')as f:
        while Path('/proc/%d'%a.pid).exists():
            state=Path('/proc/%d/stat'%a.pid).read_text().split()[2]
            if state=='Z':break
            status=Path('/proc/%d/status'%a.pid).read_text()
            gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
            f.write(json.dumps(dict(time=time.time(),pid=a.pid,status={s.split(':')[0]:s.split(':')[1].strip()for s in status.splitlines()if s.startswith(('VmRSS:','VmHWM:'))},gpu_processes=gpu.stdout))+'\n');f.flush()
            time.sleep(5)


if __name__=='__main__':main()
