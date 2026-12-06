"""少数CPU processで教師生成を再開する。旧ログは変更しない。"""
import argparse,json,os,subprocess,time,sys
from pathlib import Path
from experiments.route8.data import registry

def queue(root,scope='core',jobs=2,reverse=False):
    root=Path(root);records=registry(root);pending=[]
    roles=dict(core={'train_cached','train_additional','train_mixed','validation_8i','validation_mixed'},
        adapt={'adapt_train','adapt_validation'},test={'test_8i','test_mixed_object','test_zeroshot_and_adapt'})[scope]
    for i,r in enumerate(records):
        if r['entry']['role'] in roles and not(root/'prepared'/(r['entry']['id']+'.json')).exists():pending.append(i)
    if reverse:pending.reverse()
    running={};env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
    while pending or running:
        while pending and len(running)<jobs:
            i=pending.pop(0);r=records[i];logs=root/'jobs';logs.mkdir(exist_ok=True)
            stream=(logs/(r['entry']['id']+'.txt')).open('a')
            child=subprocess.Popen([sys.executable,'-B','-m','experiments.route8.prepare','--root',str(root),'--index',str(i),'--scope',scope],stdout=stream,stderr=subprocess.STDOUT,env=env)
            running[child]=(i,stream);print('START',i,r['entry']['id'],flush=True)
        for child,(i,stream) in list(running.items()):
            code=child.poll()
            if code is not None:
                stream.close();del running[child];print('FINISH',i,code,flush=True)
                if code:raise RuntimeError('教師生成失敗: '+records[i]['entry']['id'])
        if running:time.sleep(3)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--scope',default='core',choices=['core','adapt','test']);p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--reverse',action='store_true');a=p.parse_args();queue(a.root,a.scope,a.jobs,a.reverse)
