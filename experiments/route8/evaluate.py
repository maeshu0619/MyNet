"""Network単独とEncoder側RDOを分離する、物理Actual九点比較。"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from models.route8.features import candidate_set,context_extra,encode_extra
from models.route7.features import action_features
from experiments.route8.train import restore
from experiments.route8.data import frame_for,registry,R7
from experiments.route7_distill.train import restore as restore7
from experiments.route8.rd import score,optimize,curves
from utils.bdrate.io import save_json,sha256

def ranked(model,selector,inp,entry,mode,legacy=False):
    previous=torch.get_num_threads();torch.set_num_threads(2)
    try:
        choices=candidate_set(inp,selector,'coarse' if legacy else mode)
        with torch.no_grad():
            x=torch.from_numpy(inp['context']);a=torch.from_numpy(action_features(choices))
            if legacy:s=model(x,a)[0].numpy()
            else:
                context,q=context_extra(inp,entry);extra=torch.from_numpy(encode_extra(context,q,choices));s=model(x,a,extra)[0].numpy()
        return [dict(choices[i],policy_score=float(s[i])) for i in np.argsort(-s,kind='stable')]
    finally:torch.set_num_threads(previous)

def select(base,pool):
    valid=[(score(base,r)[0],r) for r in pool if r is not None];valid=[(s,r) for s,r in valid if s is not None]
    return min(valid,key=lambda p:(p[0],p[1]['bits']))[1]

def evaluate_frame(root,record,checkpoint,output,include_controls=True,hybrid_k=2):
    root=Path(root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if(out/'completed.json').exists():
        d=json.loads((out/'completed.json').read_text())
        if d['checkpoint_sha256']!=sha256(checkpoint) or d['hybrid_k']!=hybrid_k:raise ValueError('評価の再開設定が不一致')
        return d
    model,meta=restore(checkpoint);old,_=restore7(R7/'best_policy.pth');frame=frame_for(record);e=record['entry']
    proposals=[];began=time.perf_counter();network=[];hybrid=[];pools=[];old_network=[];old_hybrid=[];old_pools=[];prune=[]
    try:
        frame.prepare()
        # 全九点のNetwork判断を、Teacherの候補品質との比較より先に固定する。
        for v in e['voxels']:
            inp=frame.inputs(v);started=time.perf_counter()
            r=ranked(model,old,inp,e,meta['candidate_mode']);route8_seconds=time.perf_counter()-started
            start7=time.perf_counter();old_r=ranked(old,old,inp,e,'coarse',True)
            proposal=dict(voxel=v,route8=r,route7=old_r,seconds=time.perf_counter()-started,
                route8_feature_and_policy_seconds=route8_seconds,route7_policy_seconds=time.perf_counter()-start7,quality_labels_input=False)
            p=out/('proposal_'+str(v)+'.json')
            if p.exists():
                previous=json.loads(p.read_text())
                if previous['route8']!=r or previous['route7']!=old_r:raise ValueError('保存した推論判断が不一致')
            else:save_json(p,proposal)
            proposals.append(proposal)
        for prop in proposals:
            v=prop['voxel'];inp=frame.inputs(v);prune.append(inp['prune'])
            pool=[dict(inp['baseline'],method='NoEdit'),dict(inp['prune'],method='Prune100')]
            first=None
            for i,a in enumerate(prop['route8'][:hybrid_k]):
                row=frame.actual(v,a,allow_repair=meta.get('kind')!='frozen Route7 initial control')
                if i==0:first=row if row is not None else dict(inp['prune'],legal_fallback=True)
                if row is not None:pool.append(row)
            network.append(dict(first,policy_choice=prop['route8'][0],quality_reselection=False))
            pools.append(pool);hybrid.append(select(frame.base,pool))
            if include_controls:
                op=[dict(inp['baseline'],method='NoEdit'),dict(inp['prune'],method='Prune100')];first7=None
                for i,a in enumerate(prop['route7'][:2]):
                    row=frame.actual(v,a,allow_repair=False)
                    if i==0:first7=row if row is not None else dict(inp['prune'],legal_fallback=True)
                    if row is not None:op.append(row)
                old_network.append(dict(first7,quality_reselection=False));old_pools.append(op);old_hybrid.append(select(frame.base,op))
            print('EVAL8',e['id'],v,'N',network[-1]['bits'],network[-1]['d1_psnr'],network[-1]['d2_psnr'],'encodes',frame.calls,flush=True)
        coordinated=optimize(frame.base,hybrid,pools,3)
        if coordinated['status']=='ok':hybrid=coordinated['mine']
        methods=dict(GT=frame.base,Prune100=prune,Route8_Network=network,Route8_Hybrid=hybrid)
        if include_controls:
            oc=optimize(frame.base,old_hybrid,old_pools,3)
            if oc['status']=='ok':old_hybrid=oc['mine']
            teacher=frame.teacher(lambda v,inp:candidate_set(inp,old,'coarse'))
            methods.update(Route7_Network=old_network,Route7_Hybrid=old_hybrid,Teacher=teacher['mine'])
        initial_exact=None;stored_exact=None
        if include_controls and meta.get('kind')=='frozen Route7 initial control':
            initial_exact=all(all(a[k]==b[k] for k in ('bits','d1_psnr','d2_psnr')) for a,b in zip(network,old_network))
            if not initial_exact:raise RuntimeError('初期Route8と独立Route7経路のActual結果が不一致')
            previous=json.loads((R7/'validation_stage1/kl/completed.json').read_text())
            original=next((c for c in previous['cases'] if c['source']==e['source']),None)
            if original is not None:
                stored_exact=all(all(a[k]==b[k] for k in ('bits','d1_psnr','d2_psnr')) for a,b in zip(network,original['Network']))
                if not stored_exact:raise RuntimeError('保存済みRoute7 Actual検証値の再現が不一致')
        bd={name:curves(frame.base,mine) for name,mine in methods.items()}
        result=dict(entry=e,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),hybrid_k=hybrid_k,
            candidate_mode=meta['candidate_mode'],baseline=frame.base,methods=methods,BD=bd,
            additional_encode_calls=frame.calls,seconds=time.perf_counter()-began,device='cpu',GPU_bytes=0,
            initial_route7_Actual_exact=initial_exact,
            stored_route7_8i_Actual_exact=stored_exact,
            network_quality_reselection=False,hybrid_rule='top-k + GT + Prune; worst D1/D2 matched rate; 3 endpoint-fixed curve sweeps',
            side_bits_definition='Existing MYSP0001 73-byte scale/origin/count wrapper; candidate id not needed by decoder')
        save_json(out/'completed.json',result);return result
    finally:frame.close()

def aggregate(results):
    by={}
    for d in results:
        for name,values in d['BD'].items():
            for m,methods in values.items():
                for method,b in methods.items():
                    by.setdefault((d['entry']['dataset'],name,m,method),[]).append(b)
    return [dict(dataset=k[0],method=k[1],metric=k[2],interpolator=k[3],
        BD_percent=float(np.mean([r['bd_rate_percent'] for r in v])) if all(r['status']=='ok' for r in v) else None,
        status='ok' if all(r['status']=='ok' for r in v) else 'invalid; all frames retained',
        strict_legacy_status='invalid' if any(r.get('strict_status')=='invalid' for r in v) else ('ok' if all(r['status']=='ok' for r in v) else 'invalid'),
        raw_nonmonotone_frames=sum(r.get('strict_status')=='invalid' for r in v),
        errors=[r.get('error') for r in v if r['status']!='ok'],frames=len(v)) for k,v in by.items()]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hybrid-k',type=int,default=2);p.add_argument('--no-controls',action='store_true');a=p.parse_args()
    evaluate_frame(a.root,registry(a.root)[a.index],a.checkpoint,a.output,not a.no_controls,a.hybrid_k)
