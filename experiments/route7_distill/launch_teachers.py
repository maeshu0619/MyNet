"""教師生成を独立CPU processで制限並列化し、各frameの完了を永続保存する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import save_json,sha256


def main(root,jobs):
    split=load(root/'split.json')['splits']
    exposure=root/'teacher_inputs.json';rule=root/'teacher_rule.json'
    if not exposure.exists():
        save_json(exposure,dict(frames=[dict(source=r['source'],source_sha256=r['sha256']) for r in split['train']],role='Route7 Train only'))
        spec=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
        spec.update(test_exposure_sha256=sha256(exposure),route7_role='Train teacher only',validation_evidence_sha256={})
        save_json(rule,spec)
    def run(index):
        out=root/'teachers'/('train_%02d'%index)
        if(out/'final_completed.json').exists():return dict(index=index,returncode=0,reused=True)
        cmd=[sys.executable,'-B',str(ROOT/'experiments/route7_distill/teacher.py'),'--root',str(root),'--index',str(index)]
        if out.exists():cmd+=['--resume']
        with(root/('teacher_%02d_%d.stdout.txt'%(index,os.getpid()))).open('x') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'))
        row=dict(index=index,returncode=result.returncode);print('TEACHER_FINISHED',row,flush=True);return row
    with ThreadPoolExecutor(max_workers=jobs) as pool:results=list(pool.map(run,range(len(split['train']))))
    save_json(root/'teacher_batch.json',dict(results=results,success=all(r['returncode']==0 for r in results)))
    if any(r['returncode'] for r in results):raise RuntimeError('教師生成失敗。frame別ログを確認する。')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args();main(a.root,a.jobs)
