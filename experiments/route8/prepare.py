"""分割済みフレームの教師と固定候補cache。Testは凍結後だけ許可する。"""
import argparse,json
from pathlib import Path
from experiments.route8.data import registry,frame_for,prepare_cache,R7
from experiments.route7_distill.train import restore
from models.route8.features import candidate_set
from utils.bdrate.io import save_json

def _prepare_record(root,index,scope='core'):
    records=registry(root);r=records[index];role=r['entry']['role'];is_test=role.startswith('test')
    if is_test and (scope!='test' or not (root/'frozen.json').exists()):raise ValueError('Testは規則凍結後だけ生成可能')
    if not is_test and scope=='test':raise ValueError('Testではないフレーム')
    done=root/'prepared'/(r['entry']['id']+'.json');done.parent.mkdir(exist_ok=True)
    if done.exists():return
    # 外部の互換性確認processが同じframeを生成中の場合は、親の再開処理が待つ。
    f=frame_for(r);selector,_=restore(R7/'best_policy.pth')
    try:f.teacher(lambda v,inp:candidate_set(inp,selector,'coarse'))
    finally:f.close()
    entries={mode:prepare_cache(root,r,mode) for mode in ('coarse','unified')}
    save_json(done,dict(record=r,entries=entries))

def prepare_record(root,index,scope='core'):
    import fcntl
    folder=Path(root)/'locks';folder.mkdir(exist_ok=True)
    with(folder/(str(index)+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare_record(root,index,scope)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--scope',default='core');a=p.parse_args();prepare_record(a.root,a.index,a.scope)
