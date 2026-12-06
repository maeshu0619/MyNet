"""会話中断から独立したRoute8実行。既存processを停止せずPIDを記録する。"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from utils.bdrate.io import save_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--stage',default='all');a=p.parse_args();root=a.root.resolve();folder=root/'launches';folder.mkdir(exist_ok=True)
    for record in folder.glob('*.json'):
        d=json.loads(record.read_text());status=Path('/proc')/str(d['pid'])/'stat'
        fields=status.read_text().split() if status.exists() else []
        if fields and fields[2]!='Z' and fields[21]==d['start_ticks']:
            print('既に実行中:',d);return
    label=str(time.time_ns());log=root/('continuation_'+label+'.txt')
    cmd=[sys.executable,'-B','train.py','--test_route','8','--run-root',str(root),'--stage',a.stage,'--jobs',str(a.jobs)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
    with log.open('x') as out:
        child=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[2],stdin=subprocess.DEVNULL,
            stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    d=dict(pid=child.pid,start_ticks=(Path('/proc')/str(child.pid)/'stat').read_text().split()[21],
        command=cmd,log=str(log),separate_session=True)
    save_json(folder/(label+'.json'),d);print(d,flush=True)

if __name__=='__main__':main()
