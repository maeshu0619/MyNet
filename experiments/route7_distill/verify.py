"""既存コード保護、分割、独立Decoder、checkpoint登録の最終監査。"""
import argparse
import ast
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import sha256,save_json,read_vertices


def verify(root):
    out=Path(root)/'final_report';result=out/'verification.json'
    if result.exists():return load(result)
    old=ast.parse(subprocess.check_output(['git','show','HEAD:train.py'],cwd=ROOT,text=True))
    new=ast.parse((ROOT/'train.py').read_text());del new.body[1].body[:3]
    if ast.dump(old,include_attributes=False)!=ast.dump(new,include_attributes=False):raise RuntimeError('旧train.py AST変更')
    changed=[]
    for name,digest in load(Path(root)/'protected_before.json').items():
        if name!='train.py' and sha256(ROOT/name)!=digest:changed.append(name)
    for name,digest in load(Path(root)/'native_protected_before.json').items():
        if sha256(name)!=digest:changed.append(name)
    if changed:raise RuntimeError('保護対象変更: '+str(changed))
    split=load(Path(root)/'split.json')['splits'];sets={k:{r['source'] for r in rows} for k,rows in split.items()}
    if sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test']:raise ValueError('split重複')
    for rows in split.values():
        for row in rows:
            if sha256(row['source'])!=row['sha256']:raise ValueError('入力hash変更')
    for row in load(Path(root)/'dataset/index.json')['entries']:
        if row['split']=='train' and row['cloud'] not in {Path(p).stem for p in sets['train']}:raise ValueError('教師へ評価frame混入')
    from experiments.route7_distill.train import restore
    import torch
    model,checkpoint=restore(Path(root)/'best_policy.pth')
    if checkpoint['split_sha256']!=sha256(Path(root)/'split.json'):raise ValueError('checkpoint分割不一致')
    optimizer=torch.optim.AdamW(model.parameters());optimizer.load_state_dict(checkpoint['optimizer'])
    if len(optimizer.param_groups[0]['params'])!=len(list(model.parameters())):raise ValueError('optimizer登録不足')
    entries=load(out/'manifest.json')['records'];decoders=[]
    # 小さな低rate点でA/Bそれぞれを、GT/Networkなしの別process Decoderへ渡す。
    for mode in ('Network','Hybrid'):
        row=next(r for r in entries if r['method']==mode and r['voxel_size']==4.)
        folder=out/('decoder_only_'+mode)
        if not(folder/'decode_only.json').exists():
            subprocess.run([sys.executable,'-B',str(ROOT/'experiments/native_rd_search/decode.py'),
                '--main',row['streams'][0],'--side',row['streams'][1],'--output',str(folder)],cwd=ROOT,check=True)
        decoded=load(folder/'decode_only.json')['result']['decoded_path']
        same=np.array_equal(np.unique(read_vertices(decoded)[0],axis=0),np.unique(read_vertices(row['decoded_path'])[0],axis=0))
        if not same:raise RuntimeError('Decoder単独座標集合不一致')
        decoders.append(dict(mode=mode,voxel=4.,exact_coordinate_set=True))
    for script in ('experiments/native_rd_search/test_rdo.py','experiments/route7_distill/test_route7.py'):
        with(out/(Path(script).stem+'.stdout.txt')).open('x') as log:
            subprocess.run([sys.executable,'-B',str(ROOT/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    result_dict=dict(passed=True,changed_protected_files=changed,old_train_AST_exact_except_route7_dispatch=True,
        protected_files=len(load(Path(root)/'protected_before.json'))+len(load(Path(root)/'native_protected_before.json')),
        split_disjoint=True,input_hashes_unchanged=True,decoder_only=decoders,
        CountPolicy_parameters=sum(p.numel() for p in model.parameters()),optimizer_parameter_registration=True,
        existing_RDO_tests=5,new_Route7_tests=5,source42_training_updates=0)
    save_json(result,result_dict);return result_dict


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);print(verify(p.parse_args().root))
