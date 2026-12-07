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
    if (folder/'last.pth').exists():
        if torch.load(folder/'last.pth',map_location='cpu')['config']!=config:
            raise ValueError('保存済み設定と異なる再開は禁止。新しいrun-rootを使用する')
        learner.resume(folder/'last.pth')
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


def compare(root,protocol,jobs,updates,budget,hours,hyper=None):
    if (root/'comparison_done.json').exists():return
    if not (root/'prepared.json').exists():raise ValueError('全入力を先にprepareする')
    if not (root/'tests_passed.json').exists():raise ValueError('新規単体テストの合格が必要')
    started=time.perf_counter();initial=evaluate(root,Path(protocol['initial']),protocol,'v1_initial',jobs)
    reproduction(root,protocol)
    bank=probes(protocol)
    config=dict(lr=1e-4,seed=938,temperature=2.,epsilon=.1,max_actions=3,beta=1e-4,
        regularizer='entropy',proposal='v1',guard=False,resume_moments=True,
        root_step_kl=1e-4,root_step_max_kl=5e-4,root_anchor_kl=.002)
    config.update({k:v for k,v in (hyper or {}).items() if v is not None})
    config['root_step_max_kl']=5*config['root_step_kl'];config['root_anchor_max_kl']=5*config['root_anchor_kl']
    variants=[('control',{}),('root_guard',{'guard':True}),
        ('guard_cover',{'guard':True,'proposal':'rotating'}),('guard_KL',{'guard':True,'regularizer':'kl'})]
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
    # 中断再開でも途中の良いcheckpointを選定から落とさない。
    for p in (root/'evaluations').glob('*/summary.json'):
        cp=root/(p.parent.name+'.pth')
        if cp.exists() and not any(r['group']==p.parent.name for r in outcomes):
            payload=torch.load(cp,map_location='cpu')
            outcomes.append(dict(name=p.parent.name.rsplit('_',1)[0],group=p.parent.name,
                checkpoint=str(cp),step=payload['step'],config=payload['config'],summary=json.loads(p.read_text())))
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


def reproduction(root,protocol):
    path=root/'initial_reproduction.json'
    if path.exists():return
    from experiments.route8.selfplay.learning import rollout as old_rollout,restore as old_restore
    record=protocol['validation'][0];voxel=record['entry']['voxels'][4]
    model,cp=old_restore(protocol['initial']);env=Environment(root/'actual'/record['entry']['id'],record)
    try:
        with torch.no_grad():_,old=old_rollout(model,env,voxel,3,True)
        current=json.loads((root/'evaluations/v1_initial'/record['entry']['id']/('point_'+str(voxel)+'.json')).read_text())
        a,b=old['actions'],current['actions']
        if [x['action'] for x in a]!=[x['action'] for x in b] or any(x['family_prob']!=y['family_prob'] for x,y in zip(a,b)):
            raise RuntimeError('v1の実行Planまたは確率を再現できない')
        for key in ('bits','d1_psnr','d2_psnr'):
            if old['final'][key]!=current['final'][key]:raise RuntimeError('v1のActual値が不一致')
        if env.actual_calls:raise RuntimeError('互換確認で重複したActualを実施した')
        save_json(path,dict(action_exact=True,family_probability_exact=True,Actual_bits_exact=True,
            decoded_D1_D2_exact=True,new_Actual_encodes=env.actual_calls,source=record['entry']['source'],voxel=voxel))
    finally:env.close()


def extend(root,protocol,jobs,additional_updates,budget):
    path=root/'combined_comparison.json' if (root/'combined_comparison.json').exists() else root/'comparison_done.json'
    decision=json.loads(path.read_text())
    if not decision['eligible_for_long_training']:
        raise ValueError('短期Actual/全9点Validationの移行条件を満たしていないため、長期学習を拒否する')
    selection=decision['selected'];name='extended_'+selection['name'];folder=root/'training'/name
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'last.pth').exists():
        import shutil
        shutil.copy2(selection['checkpoint'],folder/'last.pth')
    before=torch.load(folder/'last.pth',map_location='cpu')
    cp=train_to(root,protocol,name,before['config'],before['step']+additional_updates,budget,probes(protocol))
    payload=torch.load(cp,map_location='cpu');fixed=root/(name+'_%06d.pth'%payload['step'])
    if not fixed.exists():
        import shutil
        shutil.copy2(cp,fixed)
    summary=evaluate(root,fixed,protocol,fixed.stem,jobs)
    save_json(root/('extension_%06d.json'%payload['step']),dict(checkpoint=str(fixed),summary=summary,
        earlier_best_preserved=selection['checkpoint']))


def local_guard_comparison(root,protocol,jobs,updates=8,budget=48):
    """実測で飽和した初期anchorだけを外し、一更新KLを維持する独立対照。"""
    if not (root/'comparison_done.json').exists():raise ValueError('最初の固定比較が完了していない')
    output=root/'combined_comparison.json'
    if output.exists():return
    started=time.perf_counter();decision=json.loads((root/'comparison_done.json').read_text())
    source=next(r for r in decision['outcomes'] if r['name']=='root_guard')
    cfg=dict(source['config'],root_anchor_kl=None,root_anchor_max_kl=None)
    name='guard_local';bank=probes(protocol);baseline=vector(decision['initial']);outcomes=list(decision['outcomes'])
    for target in sorted(set([max(1,updates//2),updates])):
        cp=train_to(root,protocol,name,cfg,target,budget,bank)
        state=torch.load(cp,map_location='cpu');fixed=root/(name+'_%06d.pth'%state['step'])
        if not fixed.exists():
            import shutil
            shutil.copy2(cp,fixed)
        summary=evaluate(root,fixed,protocol,fixed.stem,jobs)
        after=vector(summary);rootv=vector(summary,'Root_only');useful=0
        for p in (root/'evaluations'/fixed.stem).glob('*/completed.json'):
            for run in json.loads(p.read_text())['rollouts']:
                useful+=sum(a['action']['family'] in ('Add','Prune','Swap') and a['immediate_gain']>0 and a['delta_bits']<0
                    for a in run['actions'][1:])
        outcomes.append(dict(name=name,group=fixed.stem,checkpoint=str(fixed),step=state['step'],config=cfg,summary=summary,
            beats_v1=baseline is not None and after is not None and all(after[m]<baseline[m] for m in baseline),
            meaningful_follow_BD=after is not None and rootv is not None and all(after[m]<rootv[m]-.02 for m in after),
            condition_B=after is not None and all(after[m]<=-5 for m in after),useful_X2_actions=useful))
        if state['step']<target:break
    eligible=[r for r in outcomes if r['beats_v1'] and r['meaningful_follow_BD'] and r['useful_X2_actions']]
    selected=min(eligible,key=lambda r:max(vector(r['summary']).values())) if eligible else None
    save_json(output,dict(decision,outcomes=outcomes,eligible_for_long_training=bool(selected),selected=selected,
        supplemental_reason='initial-anchor saturation observed in Train; local per-update trust retained; same new Validation only',
        supplemental_seconds=time.perf_counter()-started,initial_comparison_preserved=str(root/'comparison_done.json')))
