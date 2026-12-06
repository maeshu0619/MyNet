"""今回の学習だけを待ち、正常終了後に凍結Testと論文用成果物を作る。"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time


def alive(pid):
    path = Path('/proc')/str(pid)/'stat'
    return path.exists() and path.read_text().split(') ', 1)[1].split()[0] != 'Z'


def main():
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pid', type=int, required=True);p.add_argument('--jobs', type=int, default=3);a = p.parse_args()
    with (a.root/'finish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while alive(a.pid):
            time.sleep(10)
        # 明示的な追加対照も終えてから方式を凍結する。Testを見て改良しない。
        for path in a.root.glob('auxiliary_*_launch.json'):
            import json
            auxiliary = json.loads(path.read_text())
            while alive(auxiliary['pid']):
                time.sleep(10)
        if not (a.root/'training_done.json').exists():
            raise RuntimeError('学習異常終了。Testを実行せず原因を確認する')
        for stage in ('test', 'report'):
            print('V2_FINISH', stage, flush=True)
            cmd = [sys.executable, '-B', '-m', 'experiments.route8.selfplay_v2.run', '--run-root', str(a.root), '--stage', stage, '--jobs', str(a.jobs)]
            result = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES='',
                OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', TMPDIR=str(a.root/'tmp')))
            if result.returncode:
                raise RuntimeError('最終処理失敗: '+stage)
        print('V2_COMPLETE', a.root/'report/PAPER_READY.md', flush=True)


if __name__ == '__main__':
    main()
