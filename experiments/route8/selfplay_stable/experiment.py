"""同じv1初期値・入力順による短期比較と、全九点Validation。"""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from utils.bdrate.io import save_json,sha256
from experiments.route8.frame import Frame
from experiments.route8.rd import curves
from experiments.route8.selfplay.actions import roots,features
from .environment import Environment
from .learning import Learner,rollout,restore


def probes(protocol):
    result=[]
    for record in protocol['train']:
        f=Frame(record['folder'],record['entry'])
        try:
            for v in record['entry']['voxels']:
                inp=f.inputs(v);rows=roots(inp,'novel')
                result.append((features(inp,record['entry'],rows),rows))
            if f.calls or f.model is not None or f.worker is not None:
                raise RuntimeError('Root観測は準備済みcacheだけを利用する')
        finally:f.close()
    return result


def evaluate_one(root,checkpoint,record,group):
    folder=root/'evaluations'/group/record['entry']['id'];folder.mkdir(parents=True,exist_ok=True)
    path=folder/'completed.json'
    if path.exists():
        d=json.loads(path.read_text())
        if d['checkpoint_sha256']!=sha256(checkpoint):raise ValueError('評価重みが異なる')
        return d
    model,config=restore(checkpoint);env=Environment(root/'actual'/record['entry']['id'],record)
    records=[];final=[];rootrows=[];started=time.perf_counter()
    try:
        for v in record['entry']['voxels']:
            p=folder/('point_'+str(v)+'.json')
            if p.exists():d=json.loads(p.read_text())
            else:
                with torch.no_grad():_,d=rollout(model,env,v,config,True)
                save_json(p,d)
            records.append(d);final.append(d['final']);rootrows.append(d['root_result'])
        env.frame.prepare();base=env.frame.base
        d=dict(entry=record['entry'],checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
            baseline=base,methods=dict(Network=final,Root_only=rootrows),rollouts=records,
            BD={k:curves(base,rows) for k,rows in [('Network',final),('Root_only',rootrows)]},
            new_Actual_encodes=env.actual_calls,seconds=time.perf_counter()-started)
        save_json(path,d);return d
    finally:env.close()


def aggregate(cases):
    result=[]
    for method in ('Network','Root_only'):
        for metric in ('d1','d2'):
            for interp in ('akima','pchip'):
                bs=[d['BD'][method][metric][interp] for d in cases]
                valid=[b for b in bs if b['status']=='ok' and b.get('strict_status','ok')=='ok']
                result.append(dict(method=method,metric=metric,interpolator=interp,
                    formal_BD=float(np.mean([b['bd_rate_percent'] for b in valid])) if valid else None,
                    valid=len(valid),total=len(bs),
                    raw_diagnostic=float(np.mean([b['bd_rate_percent'] for b in bs])) if all(b.get('bd_rate_percent') is not None for b in bs) else None))
    return result


def evaluate(root,checkpoint,protocol,group,jobs):
    def invoke(i):
        logs=root/'jobs';logs.mkdir(exist_ok=True)
        cmd=[sys.executable,'-B','-m','experiments.route8.selfplay_stable.run','--run-root',str(root),
            '--stage','eval-one','--checkpoint',str(checkpoint),'--group',group,'--index',str(i)]
        with (logs/(group+'_'+str(i)+'.txt')).open('a') as log:
            r=subprocess.run(cmd,stdout=log,stderr=log,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',
                OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TMPDIR=str(root/'tmp')))
        if r.returncode:raise RuntimeError('評価失敗: '+group+' '+str(i))
        return json.loads((root/'evaluations'/group/protocol['validation'][i]['entry']['id']/'completed.json').read_text())
    with ThreadPoolExecutor(max_workers=jobs) as pool:cases=list(pool.map(invoke,range(len(protocol['validation']))))
    summary=aggregate(cases);path=root/'evaluations'/group/'summary.json'
    if not path.exists():save_json(path,summary)
    return summary


def vector(summary,method='Network'):
    rows=[r for r in summary if r['method']==method and r['interpolator']=='akima']
    if len(rows)!=2 or not all(r['valid']==r['total'] for r in rows):return None
    return {r['metric']:r['formal_BD'] for r in rows}


def train_to(root,protocol,name,config,target,budget,bank):
    folder=root/'training'/name;folder.mkdir(parents=True,exist_ok=True)
    learner=Learner(protocol['initial'],config,bank)
    if (folder/'last.pth').exists():learner.resume(folder/'last.pth')
    envs={};worker=None;history=folder/'history.jsonl'
    spent=sum(json.loads(s)['metric']['new_Actual_encodes'] for s in history.read_text().splitlines()) if history.exists() else 0
    try:
        while learner.step<target and spent<budget:
            step=learner.step;record=protocol['train'][step%len(protocol['train'])]
            e=record['entry'];started=time.perf_counter()
            if e['id'] not in envs:envs[e['id']]=Environment(root/'actual'/e['id'],record)
            env=envs[e['id']]
            if worker is not None:env.worker=worker
            before=env.actual_calls;runs=[]
            # 同じGTの異なる量子化条件を対にする。行動報酬と目的関数は変更しない。
            for j in ((2*step)%9,(2*step+5)%9):
                runs.append(rollout(learner.model,env,e['voxels'][j],learner.config))
            metric=learner.update(runs);metric.update(seconds=time.perf_counter()-started,
                new_Actual_encodes=env.actual_calls-before,logical_transitions=sum(len(r['actions']) for _,r in runs))
            spent+=metric['new_Actual_encodes']
            if worker is None and env.worker is not None:worker=env.worker
            with history.open('a') as f:f.write(json.dumps(dict(metric=metric,rollouts=[r for _,r in runs]))+'\n')
            learner.save(folder/'last.pth',protocol);learner.save(folder/('step_%06d.pth'%learner.step),protocol)
            print('STABLE_UPDATE',name,json.dumps(metric),flush=True)
    finally:
        for env in envs.values():env.frame.close()
        if worker is not None:worker.close()
    return folder/'last.pth'


def compare(root,protocol,jobs,updates,budget,hours):
    if (root/'comparison_done.json').exists():return
    if not (root/'prepared.json').exists():raise ValueError('全入力を先にprepareする')
    if not (root/'tests_passed.json').exists():raise ValueError('新規単体テストの合格が必要')
    started=time.perf_counter();initial=evaluate(root,Path(protocol['initial']),protocol,'v1_initial',jobs)
    bank=probes(protocol)
    config=dict(lr=1e-4,seed=938,temperature=2.,epsilon=.1,max_actions=3,beta=1e-4,
        regularizer='entropy',proposal='v1',guard=False,resume_moments=True,
        root_step_kl=1e-4,root_step_max_kl=5e-4,root_anchor_kl=.002)
    variants=[('control',{}),('root_guard',{'guard':True}),
        ('guard_KL',{'guard':True,'regularizer':'kl'}),('guard_cover',{'guard':True,'proposal':'rotating'})]
    outcomes=[]
    for name,changes in variants:
        cfg=dict(config,**changes)
        # 予算は試行開始時に固定。改善しないまま大規模更新へ進めない。
        for target in sorted(set([max(1,updates//2),updates])):
            cp=train_to(root,protocol,name,cfg,target,budget,bank)
            payload=torch.load(cp,map_location='cpu');step=payload['step'];fixed=root/(name+'_%06d.pth'%step)
            if not fixed.exists():
                import shutil
                shutil.copy2(cp,fixed)
            group=name+'_%06d'%step;summary=evaluate(root,fixed,protocol,group,jobs)
            if not any(r['group']==group for r in outcomes):outcomes.append(dict(name=name,group=group,
                checkpoint=str(fixed),step=step,config=cfg,summary=summary))
            if step<target:break
        if time.perf_counter()-started>hours*3600:
            print('STABLE_BUDGET_STOP',name,flush=True);break
    baseline=vector(initial);qualified=[]
    for candidate in outcomes:
        after=vector(candidate['summary']);rootv=vector(candidate['summary'],'Root_only')
        learned=baseline is not None and after is not None and all(after[m]<baseline[m] for m in baseline)
        follow=after is not None and rootv is not None and all(after[m]<rootv[m]-.02 for m in after)
        candidate.update(beats_v1=learned,meaningful_follow_BD=follow,
            condition_B=after is not None and all(after[m]<=-5 for m in after))
        # 符号量とRDが同時に改善する後続X2編集も実測で確認する。
        useful=0
        for p in (root/'evaluations'/candidate['group']).glob('*/completed.json'):
            for run in json.loads(p.read_text())['rollouts']:
                useful+=sum(a['action']['family'] in ('Add','Prune','Swap') and a['immediate_gain']>0 and a['delta_bits']<0
                    for a in run['actions'][1:])
        candidate['useful_X2_actions']=useful
        if learned and follow and useful:qualified.append(candidate)
    selection=min(qualified,key=lambda r:max(vector(r['summary']).values())) if qualified else None
    save_json(root/'comparison_done.json',dict(initial=initial,outcomes=outcomes,
        eligible_for_long_training=bool(selection),selected=selection,seconds=time.perf_counter()-started,
        reason='strict all-four nine-point improvement and useful follow-up required',
        Test_used=False,Teacher_labels_used=False))
    if selection:
        # これは長期移行の適格判定。予算を超える自動の長期学習は開始しない。
        print('STABLE_QUALIFIED',selection['checkpoint'],flush=True)
