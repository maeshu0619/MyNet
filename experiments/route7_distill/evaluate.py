"""Policyの決定を品質測定より先に固定し、その後だけActual評価する。"""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from experiments.native_rd_search.pilot import load,header,quality,score
from experiments.native_rd_search.worker import Worker
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route6_diagnosis.run import curves
from experiments.native_rd_search.curve_choice import optimize
from models.route7.features import actions,action_features
from experiments.route7_distill.train import restore
from experiments.route7_distill.data import point_input
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256


class Evaluator:
    def __init__(self,output):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True);self.worker=None
        self.encodes=0;self.reused=0

    def native(self):
        if self.worker is None:self.worker=Worker(self.output/('worker_'+str(time.time_ns())))
        return self.worker

    def close(self):
        if self.worker is not None:self.worker.close()

    def realize(self,inp,action,base,folder):
        folder=Path(folder)
        if(folder/'actual.json').exists():
            self.reused+=1
            return load(folder/'actual.json')
        if action['kind']=='NoEdit':return dict(inp['baseline'],method='NoEdit')
        if(action['n0'],action['n1'])==(inp['n0'],inp['n1']):return dict(inp['prune'],method='Prune100')
        # 保存Actualの再利用は入力X2/基準streamが同一のpoint内だけに限定する。
        options=Path(inp['folder'])/'options.json'
        if options.exists():
            for old in load(options):
                if old.get('method') not in ('NoEdit',None) and header(old['actual']['streams'][1])['counts']==[action['n0'],action['n1']]:
                    self.reused+=1;return dict(old,reused_physical_Actual=True)
        folder.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter();original=read_vertices(inp['prune_path'])[0].astype(np.int64)
        candidate=correct_counts(original,action['n0'],action['n1'],0,fit_count_budget=True)
        if candidate is None:
            save_json(folder/'infeasible.json',dict(action=action,reason='bboxを含む合法X0実現不能'))
            return None
        xyz,ops=candidate;path=folder/'MINE_grid.ply'
        if not path.exists():write_geometry(path,xyz)
        actual=self.native().request('encode',folder/'codec',source=str(path),voxel=inp['baseline']['voxel_size'])
        self.encodes+=1
        if header(actual['streams'][1])['counts']!=[action['n0'],action['n1']]:raise RuntimeError('Actual保存countsが提案と不一致')
        q=quality(Path(inp['frame']),actual['decoded_path'],folder/'metric')
        worst,matched=score(base,dict(q,bits=actual['bits']))
        row=dict(actual=actual,bits=actual['bits'],bpp=actual['bits']/round(inp['baseline']['bits']/inp['baseline']['bpp']),
                 voxel_size=inp['baseline']['voxel_size'],**action,**{k:q[k] for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')},
                 worst_matched_percent=worst,matched=matched,operations=ops,method='Route7_Count',
                 actual_seconds=time.perf_counter()-started,quality_trust='physical_Actual')
        save_json(folder/'actual.json',row);return row


def merge_modes(network,hybrid):
    """A/BのcheckpointをValidationで別々に選ぶ。Testでの選び直しは行わない。"""
    if network is hybrid:return network
    merged=[]
    for a,b in zip(network['cases'],hybrid['cases']):
        if a['source']!=b['source'] or a['baseline']!=b['baseline']:raise ValueError('A/B比較条件不一致')
        merged.append(dict(a,Hybrid=b['Hybrid'],BD_Hybrid=b['BD_Hybrid'],
            Hybrid_local=b['Hybrid_local'],Hybrid_coordination=b['Hybrid_coordination']))
    return dict(network,cases=merged,hybrid_checkpoint=hybrid['checkpoint'],
        hybrid_checkpoint_sha256=hybrid['checkpoint_sha256'],hybrid_decisions=hybrid['decisions'],
        new_encodes=network['new_encodes']+hybrid['new_encodes'],reused_Actual=network['reused_Actual']+hybrid['reused_Actual'],
        seconds=network['seconds']+hybrid['seconds'],timing_scope='別checkpointを比較した評価processの合計。cold encoderの実測ではない。')


def _proposals(model,inp,ratios0,ratios1,fine=False):
    choices=actions(inp['n0'],inp['n1'],inp['n2'],ratios0,ratios1)
    with torch.no_grad():logits=model(torch.from_numpy(inp['context']),torch.from_numpy(action_features(choices)))[0].numpy()
    if fine:
        winner=choices[int(np.argmax(logits))]
        if winner['kind']!='NoEdit':
            # coarseと異なるcountを、学習済みスコアの周囲で少数提案する。品質ラベルは参照しない。
            r0=sorted(set(list(ratios0)+[np.clip(winner['ratio0']+d,.85,1.15) for d in(-.025,-.0125,0,.0125,.025)]))
            r1=sorted(set(list(ratios1)+[np.clip(winner['ratio1']+d,.8,1.1) for d in(-.025,-.0125,0,.0125,.025)]))
            choices=actions(inp['n0'],inp['n1'],inp['n2'],r0,r1)
            with torch.no_grad():logits=model(torch.from_numpy(inp['context']),torch.from_numpy(action_features(choices)))[0].numpy()
    order=np.argsort(-logits,kind='stable')
    return [dict(choices[i],policy_score=float(logits[i])) for i in order]


def proposals(model,inp,ratios0,ratios1,fine=False):
    # Count PolicyだけのCPU条件を固定し、凍結42の次回forwardのthread条件は復元する。
    previous=torch.get_num_threads()
    if previous!=2:torch.set_num_threads(2)
    try:return _proposals(model,inp,ratios0,ratios1,fine)
    finally:
        if previous!=2:torch.set_num_threads(previous)


def evaluate(root,checkpoint,teacher_roots,output,fine=False):
    output=Path(output)
    if(output/'completed.json').exists():return load(output/'completed.json')
    output.mkdir(parents=True,exist_ok=True);model,metadata=restore(checkpoint);torch.set_num_threads(2)
    rule=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
    evaluator=Evaluator(Path(root)/'actual_cache');cases=[];began=time.perf_counter();decisions=[]
    try:
        for parent in teacher_roots:
            case=load(Path(parent)/'completed.json')['cases'][0];base=case['baseline'];alone=[];hybrid=[];hybrid_pools=[]
            cloud=Path(case['source']).stem
            for b in base:
                v=b['voxel_size'];input_started=time.perf_counter();inp=point_input(parent,case,v)
                input_seconds=time.perf_counter()-input_started
                started=time.perf_counter();ranked=proposals(model,inp,rule['n0_ratios'],rule['n1_ratios'],fine)
                policy_seconds=time.perf_counter()-started
                path=output/'decisions'/(cloud+'_'+str(v)+'.json');path.parent.mkdir(exist_ok=True)
                if not path.exists():save_json(path,dict(checkpoint_sha256=sha256(checkpoint),ranked=ranked,policy_seconds=policy_seconds,
                    quality_available_to_policy=False,feature_dim=len(inp['context'])))
                measured=[];attempts=0;first=None
                # Aは最上位1候補だけ。合法実現不能時はPruneへ戻す。品質による再選択はしない。
                for rank,a in enumerate(ranked[:2]):
                    # 同じ入力/基準X2/countはcheckpoint間でも一度だけActual測定する。
                    digest=sha256(inp['prune']['actual']['streams'][0])[:16]
                    cache=evaluator.output/cloud/str(v)/digest/('%d_%d'%(a['n0'],a['n1']))
                    row=evaluator.realize(inp,a,base,cache)
                    attempts+=1
                    if rank==0:first=row if row is not None else dict(inp['prune'],method='Prune100_legal_fallback')
                    if row is not None:measured.append(row)
                alone.append(dict(first,method='Route7_Network',policy_choice=ranked[0],policy_seconds=policy_seconds))
                # BだけがEncoder Original GT品質を使う。無編集/Pruneを含める。
                pool=[dict(b,method='NoEdit'),dict(inp['prune'],method='Prune100')]+measured
                hybrid_pools.append(pool)
                supported=[(score(base,r)[0],r) for r in pool];supported=[(s,r) for s,r in supported if s is not None]
                selected=min(supported,key=lambda pair:(pair[0],pair[1]['bits']))[1]
                hybrid.append(dict(selected,method='Route7_Hybrid',policy_proposals=2,selection='Actual両D1/D2 worst同品質レート差。'))
                decisions.append(dict(cloud=cloud,voxel=v,top=ranked[0],policy_seconds=policy_seconds,
                    input_feature_seconds=input_seconds,attempts=attempts))
                print('ROUTE7_VAL',cloud,v,'A',first['bits'],first['d1_psnr'],first['d2_psnr'],flush=True)
            local=list(hybrid);coordinated=optimize(base,local,hybrid_pools,3)
            if coordinated['status']=='ok':hybrid=[dict(r,method='Route7_Hybrid') for r in coordinated['mine']]
            cases.append(dict(source=case['source'],baseline=base,Prune100=case['Prune100'],Hybrid_local=local,
                Hybrid_coordination={k:v for k,v in coordinated.items() if k!='mine'},
                Teacher=load(Path(parent)/'final_completed.json')['cases'][0]['mine'],Network=alone,Hybrid=hybrid,
                BD_Network=curves(base,alone),BD_Hybrid=curves(base,hybrid)))
        result=dict(cases=cases,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                    new_encodes=evaluator.encodes,reused_Actual=evaluator.reused,seconds=time.perf_counter()-began,
                    decisions=decisions,fine=fine,A_uses_quality_selection=False,B_policy_proposals=2)
        save_json(output/'completed.json',result);return result
    finally:evaluator.close()
