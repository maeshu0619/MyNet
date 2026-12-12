"""常駐Nativeを利用し、完成軌跡の正しい方策勾配を保持するdriver。"""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from utils.bdrate.io import save_json,sha256
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate,vector
from .fast_worker import FastWorker
from .fast_environment import FastEnvironment
from .learning import Learner,action_rollout,rollout,restore


def evaluate(root,checkpoint,protocol,config,args,worker):
    from .run import atomic_json,evaluation_tag
    diagnostic=args.validation_mode=='diagnostic';tag=evaluation_tag(checkpoint,diagnostic,args.diagnostic_voxels)
    saved=root/'validation'/tag/'summary.json'
    if saved.exists():return json.loads(saved.read_text())
    # 推論用モデルの初期化が訓練の乱数列を消費しないようにする。
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate());cases=[]
    try:
        model,_=restore(checkpoint);count=min(args.validation_frames or len(protocol['validation']),len(protocol['validation']))
        for i,record in enumerate(protocol['validation'][:count]):
            folder=root/'validation'/tag/record['entry']['id'];folder.mkdir(parents=True,exist_ok=True)
            if (folder/'completed.json').exists():cases.append(json.loads((folder/'completed.json').read_text()));continue
            env=FastEnvironment(root/'fast_actual'/record['entry']['id'],record,worker,metric_threads=config.get('metric_threads',2));runs=[];started=time.perf_counter()
            try:
                chosen=args.diagnostic_voxels if diagnostic else record['entry']['voxels']
                for j,v in enumerate(chosen):
                    path=folder/('point_'+str(v)+'.json')
                    print('ROUTE9_VALIDATION '+tag+' frame='+str(i+1)+'/'+str(count)+' point='+str(j+1)+'/'+str(len(chosen)),flush=True)
                    if path.exists():row=json.loads(path.read_text())
                    else:
                        with torch.no_grad():_,row,_=rollout(model,env,v,config,dict(temperature=2.,epsilon=.1,count_width=.02),greedy=True)
                        save_json(path,row)
                    runs.append(row)
                methods=dict(Network=[r['final'] for r in runs],Root_only=[r['root_result'] for r in runs])
                case=dict(entry=record['entry'],checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),baseline=env.frame.base,
                    methods=methods,rollouts=runs,BD=None if diagnostic else {n:curves(env.frame.base,x) for n,x in methods.items()},
                    evaluation_class='diagnostic; not BD-rate' if diagnostic else 'all-nine strict BD',
                    new_Actual_encodes=env.actual_calls,reused_states=env.reused_calls,seconds=time.perf_counter()-started,
                    native_contract=worker.contract)
                save_json(folder/'completed.json',case);cases.append(case)
            finally:env.close()
        result=dict(tag=tag,checkpoint=str(checkpoint),summary=None if diagnostic else aggregate(cases),
            evaluation_class='diagnostic; not BD-rate' if diagnostic else 'formal all-nine',
            new_Actual_encodes=sum(c['new_Actual_encodes'] for c in cases),native_contract=worker.contract)
        atomic_json(saved,result);return result
    finally:
        torch.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])


def train(root,protocol,config,args,monitor=None):
    from .run import atomic_json,save_step,sample_record,acceptable_validation
    learner=Learner(protocol['initial'],config);learner.action_step=0
    last=root/'last.json'
    if last.exists():
        p=json.loads(last.read_text());checkpoint=Path(p['checkpoint'])
        if sha256(checkpoint)!=p['sha256']:raise ValueError('checkpoint hash不一致')
        payload=torch.load(checkpoint,map_location='cpu')
        if payload['config']!=config:raise ValueError('再開設定が保存時と不一致')
        learner.resume(payload)
    else:checkpoint=save_step(root,learner,protocol)
    initial=root/'steps/000000/checkpoint.pth'
    target=args.max_updates if args.max_updates is not None else config['episodes']*config['steps_per_episode']
    action_units=config['execution']=='streaming'
    progress=lambda:learner.action_step if action_units else learner.step
    if target<progress():raise ValueError('既存Stepより小さい上限')
    started=time.perf_counter();envs={};worker=None;last_validation=-1
    control=root/'validation_control.json';stale=json.loads(control.read_text())['stale'] if control.exists() else 0
    used=sum(json.loads(p.read_text()).get('new_Actual_encodes',0) for p in (root/'actions').glob('*.json'))
    (root/'actions').mkdir(exist_ok=True);journal=root/'pending.json'
    def validate(cp):
        nonlocal stale,last_validation
        if monitor is not None:monitor.status('validation',checkpoint=str(cp))
        value=evaluate(root,cp,protocol,config,args,worker);last_validation=progress()
        if monitor is not None:monitor.record_validation(value)
        if value['summary'] is None or (args.validation_frames and args.validation_frames!=len(protocol['validation'])):return
        score=vector(value['summary']);ref=root/'reference_validation.json';best=root/'best_validation.json';step=int(cp.parent.name)
        if score is not None and not ref.exists():atomic_json(ref,dict(score=score,step=step,checkpoint=str(cp)))
        if ref.exists():
            reference=json.loads(ref.read_text())['score'];previous=json.loads(best.read_text())['score'] if best.exists() else None
            if acceptable_validation(score,reference,previous):
                atomic_json(best,dict(score=score,step=step,action_step=learner.action_step,checkpoint=str(cp),trained=step>0,
                    selection='strict full-validation worst Akima; neither metric worse than reference',Test_used=False));stale=0
            else:stale+=1
        atomic_json(control,dict(stale=stale,step=learner.action_step))
    def validation_pair():
        if not args.skip_initial_validation and not (root/'reference_validation.json').exists():validate(initial)
        validate(checkpoint)
    try:
        print('ROUTE9_FAST_START action_steps='+str(learner.action_step)+
            ' optimizer_updates='+str(learner.step)+' target='+str(target)+
            ' unit='+('action' if action_units else 'completed trajectory / optimizer update'),flush=True)
        worker=FastWorker(root/('native_'+str(time.time_ns())),config['native_backend'],config['native_threads'],args.native_memory_mib)
        contract=root/'native_contract.json'
        if contract.exists() and json.loads(contract.read_text())['contract']!=worker.contract:
            raise ValueError('Native実行条件が変化した。新規run-rootに重みを読み込む')
        if not contract.exists():save_json(contract,worker.info)
        learner.native_contract=worker.info
        if config.get('initial_validation')=='before' and not args.skip_initial_validation and learner.action_step==0:validate(initial)
        while progress()<target and used<args.actual_budget and time.perf_counter()-started<args.hours*3600:
            record,v=sample_record(protocol,learner.step,config['seed']);key=record['entry']['id'];prep=time.perf_counter()
            if monitor is not None:monitor.status('preparing_frame',next_optimizer_update=learner.step+1,source=key,voxel=v)
            if monitor is not None and not action_units:monitor.step_start(learner.step+1,target,v)
            if key not in envs:envs[key]=FastEnvironment(root/'fast_actual'/key,record,worker,metric_threads=config.get('metric_threads',2))
            env=envs[key];env.prepare(v)
            if any(x['status']!='ok' or x.get('strict_status','ok')!='ok' for m in curves(env.frame.base,env.frame.base).values() for x in m.values()):
                raise ValueError('現在のNative backendのGT九点がstrict-invalid。訓練を継続しない')
            print('ROUTE9_FRAME_READY '+key+' voxel='+str(v)+' prepare_seconds='+str(round(time.perf_counter()-prep,2)),flush=True)
            print('ROUTE9_STEP_START '+str(learner.step+1)+'/'+str(target)+' voxel='+str(v),flush=True)
            stream=action_rollout(learner.model,env,v,config,learner.curriculum.settings(),learner.baseline,prepared=True)
            base_step=learner.action_step;base_progress=progress();replay=0;before_calls=env.actual_calls
            if journal.exists():
                pending=json.loads(journal.read_text())
                if pending['base_optimizer_step']==learner.step:replay=pending['action_step']-base_step
                elif pending['base_optimizer_step']<learner.step:journal.unlink()
                else:raise ValueError('未完了軌跡のcheckpointが不一致')
            # action記録後・journal更新前の中断も、同じ方策と乱数から再生する。
            for k in range(config['max_decisions']):
                path=root/'actions'/('%06d.json'%(base_step+k+1))
                if not path.exists():break
                try:old=json.loads(path.read_text())
                except json.JSONDecodeError:path.rename(path.with_suffix('.interrupted_'+str(time.time_ns())));break
                if old['optimizer_step']!=learner.step:raise ValueError('行動journalのoptimizer世代不一致')
                replay=max(replay,k+1)
            completed=False
            for phase in range(config['max_decisions']):
                if action_units and learner.action_step>=target:break
                n=learner.action_step+1;t=time.perf_counter();calls=env.actual_calls
                if monitor is not None:monitor.status('evaluating_action',next_optimizer_update=learner.step+1,decision=phase+1)
                print('ROUTE9_ACTION_START action='+str(n)+' step='+str(learner.step+1)+' decision='+str(phase+1)+'/'+str(config['max_decisions']),flush=True)
                item=next(stream);seconds=time.perf_counter()-t;learner.action_step=n
                result=dict(action_step=n,optimizer_step=learner.step,source=record['entry']['source'],voxel=v,
                    frame_preparation_seconds=time.perf_counter()-prep-seconds if phase==0 else 0.,
                    seconds=seconds,new_Actual_encodes=env.actual_calls-calls,audit=item['audit'],timing=env.last_timings)
                path=root/'actions'/('%06d.json'%n)
                if phase<replay:
                    old=json.loads(path.read_text())
                    if old['audit']['action']!=result['audit']['action'] or old['audit']['reward']!=result['audit']['reward']:
                        raise RuntimeError('中断軌跡の再生が不一致')
                else:
                    save_json(path,result);used+=result['new_Actual_encodes']
                atomic_json(journal,dict(base_optimizer_step=learner.step,action_step=n))
                print('ROUTE9_ACTION_DONE '+str(n)+' seconds='+str(round(seconds,3))+' family='+item['audit']['action']['family']+
                    ' reward='+str(item['audit']['reward'])+' reused_replay='+str(phase<replay),flush=True)
                if seconds>=10:print('ROUTE9_SLOW_ACTION '+json.dumps(result['timing']),flush=True)
                if item['finished']:
                    try:next(stream);raise RuntimeError('終了した軌跡が継続した')
                    except StopIteration as stop:run=stop.value
                    t=time.perf_counter();metric=learner.update(run)
                    metric.update(action_step=n,action_steps_in_trajectory=n-base_step,update_seconds=time.perf_counter()-t,
                        episode=(progress()-1)//config['steps_per_episode']+1,step_in_episode=(progress()-1)%config['steps_per_episode']+1,
                        seconds=sum(json.loads((root/'actions'/('%06d.json'%i)).read_text())['seconds'] for i in range(base_step+1,n+1)),
                        new_Actual_encodes=env.actual_calls-before_calls,reused_states=env.reused_calls)
                    metric['action_seconds']=metric['seconds'];metric['seconds']+=metric['update_seconds']
                    metric['sampling']=run[2][2]
                    metric['frame_preparation_seconds']=json.loads((root/'actions'/('%06d.json'%(base_step+1))).read_text())['frame_preparation_seconds']
                    # Route1のStep表示と同様、データ準備を含む実経過時間も別に保持する。
                    metric['wall_seconds']=time.perf_counter()-prep
                    checkpoint=save_step(root,learner,protocol,dict(metric=metric,rollout=run[1]));journal.unlink();completed=True
                    if monitor is not None:monitor.record_step(dict(metric=metric,rollout=run[1]))
                    else:print('ROUTE9_OPTIMIZER_UPDATE '+json.dumps(metric),flush=True)
                    break
            if not completed:break
            if progress()//config['validation_every']>base_progress//config['validation_every']:validation_pair()
            if progress()>=2*config['validation_every'] and stale>=config['patience']:break
        if last_validation!=progress() and learner.step>0:validation_pair()
        atomic_json(root/'training_status.json',dict(action_steps=learner.action_step,optimizer_updates=learner.step,requested_steps=target,
            training_new_Actual_encodes=used,seconds=time.perf_counter()-started,convergence_claimed=False,
            diagnostic_only=args.validation_mode=='diagnostic',Test_used=False,pending_trajectory=journal.exists(),
            step_unit='one real action transition' if action_units else 'one completed trajectory and optimizer update'))
    finally:
        for env in envs.values():env.close()
        if worker is not None:worker.close()
