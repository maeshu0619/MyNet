"""会話が中断しても、正常な学習終了後の凍結Testと集計を完了させる。"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path

def alive(pid):
    p=Path('/proc')/str(pid)/'stat'
    if not p.exists():return False
    return p.read_text().split(') ',1)[1].split()[0]!='Z'

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--pid',type=int,required=True);p.add_argument('--jobs',type=int,default=3);a=p.parse_args()
    with(a.root/'finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while alive(a.pid):time.sleep(10)
        if not(a.root/'training_done.json').exists():raise RuntimeError('学習が異常終了。train_final_source.txtを確認し、結果を成功扱いしない')
        for stage in ('test','report'):
            command=[sys.executable,'-B','train.py','--test_route','8','--run-root',str(a.root),'--stage',stage,'--jobs',str(a.jobs)]
            print('SELF_FINISH_STAGE',stage,flush=True)
            result=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1'))
            if result.returncode:raise RuntimeError('最終処理が失敗: '+stage)
        print('SELF_FINISHED',a.root/'report/results.xlsx',flush=True)

if __name__=='__main__':main()
