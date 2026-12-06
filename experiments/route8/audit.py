"""Route7保存教師だけによる初期一致・順位・条件別誤差の監査。新Testは読まない。"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiments.route7_distill.train import restore
from experiments.route6_diagnosis.analyze import matched
from models.route8.policy import CountPolicy
from utils.bdrate.io import save_json,sha256

def audit(root):
    root=Path(root);out=root/'audit';out.mkdir(exist_ok=True)
    source=Path('/data/maejima/log/independent_experiments/route7_20261205_0025');old,_=restore(source/'best_policy.pth')
    new=CountPolicy();new.initialize(source/'best_policy.pth');torch.set_num_threads(2);records=[];equal=0
    index=json.loads((source/'dataset/index.json').read_text())
    for e in index['entries']:
        cache=np.load(e['npz']);meta=json.loads(Path(e['npz']).with_suffix('.json').read_text());x=torch.from_numpy(cache['context']);a=torch.from_numpy(cache['actions'])
        with torch.no_grad():p=old(x,a)[0];q=new(x,a,torch.ones(len(a),12))[0]
        if not torch.equal(p,q):raise RuntimeError('Route7初期Forwardが不一致')
        equal+=1;order=np.argsort(-p.numpy(),kind='stable');valid=cache['mask'];best=np.where(valid)[0][int(cache['cost'][valid].argmin())]
        costs=np.full((len(a),2),np.nan)
        for i,r in enumerate(meta['quality_labels_only']):
            if r is None:continue
            for j,m in enumerate(('d1','d2')):
                base=json.loads((Path(e['root'])/'completed.json').read_text())['cases'][0]['baseline']
                c=matched(base,r,m,'pchip')['rate_percent']
                if c is not None:costs[i,j]=c
        best_n1=meta['choices'][best]['n1'];groups={}
        for n1 in {a['n1'] for a in meta['choices']}:
            s=p.numpy()[[i for i,a in enumerate(meta['choices']) if a['n1']==n1]];mx=s.max();groups[n1]=float(mx+np.log(np.exp(s-mx).mean()))
        n1_order=sorted(groups,key=lambda n:-groups[n]);conditional=[i for i in order if meta['choices'][i]['n1']==best_n1]
        row=dict(split=e['split'],cloud=e['cloud'],voxel=e['voxel'],N0_log=cache['context'][1],N1_log=cache['context'][2],
            relative_density=cache['context'][5],regret_pp=float(cache['cost'][order[0]]-cache['cost'][best]) if valid[order[0]] else None,
            n1_rank=n1_order.index(best_n1)+1,conditional_n0_rank=conditional.index(best)+1)
        for k in (1,2,4,8):row['top'+str(k)]=best in order[:k]
        for j,m in enumerate(('d1','d2')):
            ok=np.isfinite(costs[:,j]);ids=np.where(ok)[0];t=ids[int(costs[ok,j].argmin())]
            row[m+'_best_rank']=int(np.where(order==t)[0][0])+1
        teacher=meta['teacher_curve'];local=meta['teacher_local']
        row['local_vs_curve_changed']=(teacher['bits'],teacher['d1_psnr'],teacher['d2_psnr'])!=(local['bits'],local['d1_psnr'],local['d2_psnr'])
        records.append(row)
    frame=pd.DataFrame(records);frame.to_csv(out/'route7_rank_audit.csv',index=False)
    with pd.ExcelWriter(out/'route7_rank_audit.xlsx') as writer:
        frame.to_excel(writer,sheet_name='All_points',index=False)
        frame.groupby(['split','voxel']).mean(numeric_only=True).to_excel(writer,sheet_name='By_voxel')
        frame.groupby('split').mean(numeric_only=True).to_excel(writer,sheet_name='Summary')
        frame.corr(numeric_only=True).to_excel(writer,sheet_name='Correlation_not_causality')
    result=dict(initial_exact_forward_points=equal,original_parameters=sum(p.numel() for p in old.parameters()),
        route8_parameters=sum(p.numel() for p in new.parameters()),source_checkpoint_sha256=sha256(source/'best_policy.pth'),
        validation=frame[frame.split=='validation'].mean(numeric_only=True).to_dict(),
        training=frame[frame.split=='train'].mean(numeric_only=True).to_dict(),old_test_used_for_new_training=False)
    save_json(out/'initial_verified.json',result);print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);audit(p.parse_args().root)
