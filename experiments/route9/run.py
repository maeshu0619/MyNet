"""Route9の分割固定・訓練・全九点検証・保存再開・推論を実行する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from models.route9.args import Settings,validate
from utils.bdrate.io import save_json,sha256
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate,vector
from .data import FrozenFrame,Environment
from .learning import Learner,restore,rollout
from .log_paths import LOG_ROOT,default_run_root,allowed_root,publish

BASE=Path('/data/maejima/log/independent_experiments')
STABLE=BASE/'route8_stable_20261207_0220'
SELF=BASE/'route8_self_20261205_2120'
INITIAL=STABLE/'best_verified_control_000008.pth'


def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp_'+str(time.time_ns()));save_json(tmp,value);tmp.replace(path)


def setup(root,checkpoint,manifest=None):
    path=root/'protocol.json'
    if path.exists():
        p=json.loads(path.read_text())
        if p['schema']!='route9_actual_hierarchy':raise ValueError('旧経路のrun-rootへ追記しない')
        if sha256(p['initial'])!=p['initial_sha256']:raise ValueError('初期checkpointが変化')
        return p
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('新規run-rootを指定する')
    print('ROUTE9_PREPARE 入力hash・固定GT・データ分割を照合中: '+str(root),flush=True)
    old=json.loads((STABLE/'protocol.json').read_text());more=json.loads((SELF/'protocol.json').read_text())
    val=old['validation'];records=old['train']+more['train']
    if manifest:
        declared=json.loads(Path(manifest).read_text());records=declared['train'];val=declared['validation']
    held={r['entry']['source_sha256'] for r in val};train=[];excluded=[];seen=set()
    for record in records:
        e=record['entry']
        if e['source_sha256'] in held:raise ValueError('Train/Validation重複')
        if e['source_sha256'] in seen:continue
        seen.add(e['source_sha256'])
        if 'test' in e.get('role','').lower():raise ValueError('Testを訓練登録しない')
        if sha256(e['source'])!=e['source_sha256']:raise ValueError('入力hash不一致')
        try:
            f=FrozenFrame(record);values=curves(f.base,f.base)
            if any(v['status']!='ok' or v.get('strict_status','ok')!='ok' for m in values.values() for v in m.values()):
                raise ValueError('GT全九点のRD曲線がstrict-invalid')
            train.append(record)
            print('ROUTE9_PREPARE Train '+str(len(train))+' '+e['id'],flush=True)
        except (FileNotFoundError,ValueError,KeyError) as err:
            excluded.append(dict(source=e['source'],reason=str(err)))
    if not train or not val:raise ValueError('準備済みの有効なTrain/Validationが不足')
    for r in val:
        if sha256(r['entry']['source'])!=r['entry']['source_sha256']:raise ValueError('Validation入力変更')
        f=FrozenFrame(r)
        if len(f.base)!=9:raise ValueError('全九点が必要')
    p=dict(schema='route9_actual_hierarchy',initial=str(checkpoint),initial_sha256=sha256(checkpoint),
        train=train,validation=val,test=[],excluded_training=excluded,
        reused_actual_roots=[str(STABLE/'actual'),str(SELF/'actual')],
        split='only declared previous Train and fixed Validation; no previous Test use; known sequences, not new-object generalization',
        codec='AE0 SR2; physical main+side; Original GT MPEG D1/D2; original GT bpp denominator',
        created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat())
    # 旧ファイルは全て読み取り専用。train.pyの追加dispatchだけを別途検算する。
    protected=json.loads((STABLE/'protected.json').read_text());expected=protected.pop('train.py')
    source=Path('train.py').read_text();start=source.index('    from models.route9.entry import requested')
    end=source.index('    from models.route8.entry import requested',start)
    previous=source[:start]+source[end:]
    if hashlib.sha256(previous.encode()).hexdigest()!=expected:raise RuntimeError('旧train.pyが追加dispatch以外にも変化')
    protected.update({str(p):sha256(p) for d in ['experiments/route8/selfplay_stable','experiments/route8/selfplay_v2'] for p in Path(d).glob('*.py')})
    protected[str(checkpoint)]=sha256(checkpoint);save_json(root/'protected.json',protected)
    save_json(root/'train_dispatch_audit.json',dict(old_body_exact=True,old_sha256=expected,new_sha256=sha256('train.py')))
    save_json(path,p)
    return p


def sample_record(protocol,step,seed):
    groups={}
    for r in protocol['train']:groups.setdefault(r['entry']['dataset'],[]).append(r)
    labels=sorted(groups);ds=step%len(labels);records=groups[labels[ds]]
    choices=[(r,v) for r in records for v in r['entry']['voxels']];index=step//len(labels)
    permutation=np.random.RandomState(seed+1009*(index//len(choices))+ds).permutation(len(choices))
    return choices[int(permutation[index%len(choices)])]


def evaluate_one(root,checkpoint,protocol,index,tag,diagnostic=False,voxels=(2.,3.)):
    record=protocol['validation'][index];folder=root/'validation'/tag/record['entry']['id'];folder.mkdir(parents=True,exist_ok=True)
    result=folder/'completed.json'
    if result.exists():
        d=json.loads(result.read_text())
        if d['checkpoint_sha256']!=sha256(checkpoint):raise ValueError('Validation checkpoint hash不一致')
        return d
    model,p=restore(checkpoint);env=Environment(root/'actual'/record['entry']['id'],record,protocol['reused_actual_roots'])
    settings=dict(temperature=2.,epsilon=.1,count_width=.02,phase=0);runs=[];started=time.perf_counter()
    chosen=list(voxels) if diagnostic else record['entry']['voxels']
    try:
        for v in chosen:
            point_started=time.perf_counter()
            print('ROUTE9_VALIDATION_POINT_START '+record['entry']['id']+' voxel='+str(v),flush=True)
            path=folder/('point_'+str(v)+'.json')
            if path.exists():row=json.loads(path.read_text())
            else:
                with torch.no_grad():_,row,_=rollout(model,env,v,p['config'],settings,greedy=True)
                save_json(path,row)
            runs.append(row)
            print('ROUTE9_VALIDATION_POINT_DONE '+record['entry']['id']+' voxel='+str(v)+' seconds='+str(round(time.perf_counter()-point_started,2)),flush=True)
        methods=dict(Network=[r['final'] for r in runs],Root_only=[r['root_result'] for r in runs])
        d=dict(entry=record['entry'],checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
            baseline=env.frame.base,methods=methods,rollouts=runs,
            BD=None if diagnostic else {name:curves(env.frame.base,rows) for name,rows in methods.items()},
            evaluation_class='diagnostic RD points; not BD-rate' if diagnostic else 'all-nine strict BD',
            new_Actual_encodes=env.actual_calls,reused_states=env.reused_calls,seconds=time.perf_counter()-started)
        save_json(result,d);return d
    finally:env.close()


def evaluate(root,checkpoint,protocol,jobs,diagnostic=False,voxels=(2.,3.),frames=None):
    tag=evaluation_tag(checkpoint,diagnostic,voxels)
    count=min(frames or len(protocol['validation']),len(protocol['validation']))
    def invoke(i):
        folder=root/'jobs';folder.mkdir(exist_ok=True)
        cmd=[sys.executable,'-B','-m','experiments.route9.run','--run-root',str(root),'--stage','eval-one',
            '--checkpoint',str(checkpoint),'--eval-index',str(i),'--eval-tag',tag]
        if diagnostic:cmd+=['--validation-mode','diagnostic','--diagnostic-voxels']+list(map(str,voxels))
        with (folder/(tag+'_'+str(i)+'.txt')).open('a') as log:
            r=subprocess.run(cmd,stdout=log,stderr=log,env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',CUDA_VISIBLE_DEVICES=''))
        if r.returncode:raise RuntimeError('Validation失敗。jobsログ参照')
        return json.loads((root/'validation'/tag/protocol['validation'][i]['entry']['id']/'completed.json').read_text())
    started=time.perf_counter();case_map={}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending={pool.submit(invoke,i):i for i in range(count)}
        while pending:
            completed,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for task in completed:case_map[pending.pop(task)]=task.result()
            points=len(list((root/'validation'/tag).glob('*/point_*.json')))
            print('ROUTE9_VALIDATION '+tag+' frames='+str(len(case_map))+'/'+str(count)+
                ' points='+str(points)+'/'+str(count*(len(voxels) if diagnostic else 9))+
                ' seconds='+str(round(time.perf_counter()-started,1)),flush=True)
    cases=[case_map[i] for i in range(count)]
    summary=dict(tag=tag,checkpoint=str(checkpoint),evaluation_class='diagnostic; not BD-rate' if diagnostic else 'formal all-nine',
        summary=None if diagnostic else aggregate(cases),new_Actual_encodes=sum(c['new_Actual_encodes'] for c in cases))
    atomic_json(root/'validation'/tag/'summary.json',summary);return summary


def evaluation_tag(checkpoint,diagnostic,voxels):
    stem=checkpoint.parent.name if checkpoint.parent.name.isdigit() else checkpoint.stem
    return stem+('_diagnostic_'+hashlib.sha256(str(list(voxels)).encode()).hexdigest()[:8] if diagnostic else '_full')


def save_step(root,learner,protocol,record=None):
    folder=root/'steps'/('%06d'%learner.step)
    if folder.exists():
        # 中断途中の新規成果物だけを退避し、既存のstepを黙って上書きしない。
        folder.rename(folder.with_name(folder.name+'_incomplete_'+str(time.time_ns())))
    folder.mkdir(parents=True)
    path=folder/'checkpoint.pth';temp=folder/'checkpoint.tmp';torch.save(learner.payload(protocol),temp);temp.replace(path)
    if record is not None:save_json(folder/'measurement.json',record)
    atomic_json(root/'last.json',dict(step=learner.step,checkpoint=str(path),sha256=sha256(path)))
    return path


def acceptable_validation(score,reference,previous):
    # 片方の改善で他方の初期性能悪化を隠してcheckpointを採用しない。
    return score is not None and all(score[k]<=reference[k] for k in ('d1','d2')) and (
        previous is None or max(score.values())<max(previous.values()))


def train(root,protocol,config,a,monitor=None):
    learner=Learner(protocol['initial'],config);last=root/'last.json'
    if last.exists():
        pointer=json.loads(last.read_text());p=torch.load(pointer['checkpoint'],map_location='cpu')
        if sha256(pointer['checkpoint'])!=pointer['sha256']:raise ValueError('再開checkpoint hash不一致')
        if p['config']!=config:raise ValueError('学習設定を変えた再開は禁止。新規run-rootを使用する')
        learner.resume(p);checkpoint=Path(pointer['checkpoint'])
    else:checkpoint=save_step(root,learner,protocol)
    target=a.max_updates if a.max_updates is not None else config['episodes']*config['steps_per_episode']
    if target<learner.step:raise ValueError('終了済みstepより小さい上限')
    diagnostic=a.validation_mode=='diagnostic';envs={};worker=None;started=time.perf_counter()
    control=root/'validation_control.json';stale=json.loads(control.read_text())['stale'] if control.exists() else 0
    used=sum(json.loads(p.read_text())['metric']['new_Actual_encodes'] for p in (root/'steps').glob('*/measurement.json') if p.parent.name.isdigit())
    def validation(cp):
        nonlocal stale
        if monitor is not None:monitor.status('validation',checkpoint=str(cp))
        v=evaluate(root,cp,protocol,a.jobs,diagnostic,a.diagnostic_voxels,a.validation_frames)
        if monitor is not None:monitor.record_validation(v)
        if diagnostic:return
        if a.validation_frames and a.validation_frames!=len(protocol['validation']):return
        score=vector(v['summary']);best_path=root/'best_validation.json';previous=None
        if best_path.exists():previous=json.loads(best_path.read_text())
        ref_path=root/'reference_validation.json'
        if score is not None and not ref_path.exists():
            atomic_json(ref_path,dict(score=score,step=learner.step,checkpoint=str(cp)))
        reference=json.loads(ref_path.read_text())['score'] if ref_path.exists() else None
        if reference is not None and acceptable_validation(score,reference,previous['score'] if previous else None):
            atomic_json(best_path,dict(checkpoint=str(cp),score=score,step=learner.step,
                trained=learner.step>0,selection='strict full-validation worst Akima; neither metric worse than reference',Test_used=False));stale=0
        else:stale+=1
        atomic_json(control,dict(stale=stale,step=learner.step,checkpoint=str(cp)))
    try:
        print('ROUTE9_TRAIN_START updates='+str(learner.step)+'/'+str(target)+' 初期Validation='+str(not a.skip_initial_validation and learner.step==0),flush=True)
        if not a.skip_initial_validation and learner.step==0:validation(checkpoint)
        while learner.step<target and used<a.actual_budget and time.perf_counter()-started<a.hours*3600:
            step_started=time.perf_counter()
            record,v=sample_record(protocol,learner.step,config['seed']);key=record['entry']['id']
            if monitor is not None:monitor.status('preparing_frame',next_optimizer_update=learner.step+1,source=key,voxel=v)
            if monitor is not None:monitor.step_start(learner.step+1,target,v)
            print('ROUTE9_STEP_START '+str(learner.step+1)+'/'+str(target)+' '+key+' voxel='+str(v),flush=True)
            if key not in envs:envs[key]=Environment(root/'actual'/key,record,protocol['reused_actual_roots'])
            env=envs[key]
            if worker is not None:env.worker=worker
            before=env.actual_calls;t0=time.perf_counter()
            run=rollout(learner.model,env,v,config,learner.curriculum.settings(),learner.baseline)
            t1=time.perf_counter();metric=learner.update(run);metric.update(rollout_seconds=t1-t0,update_seconds=time.perf_counter()-t1,
                seconds=time.perf_counter()-t0,new_Actual_encodes=env.actual_calls-before,reused_states=env.reused_calls,
                sampled_decisions=len(run[1]['actions']))
            metric['sampling']=run[2][2]
            metric['wall_seconds']=time.perf_counter()-step_started
            used+=metric['new_Actual_encodes']
            if worker is None and env.worker is not None:worker=env.worker
            checkpoint=save_step(root,learner,protocol,dict(metric=metric,rollout=run[1]))
            if monitor is not None:monitor.record_step(dict(metric=metric,rollout=run[1]))
            else:print('ROUTE9_UPDATE',json.dumps(metric),flush=True)
            if learner.step%config['validation_every']==0:validation(checkpoint)
            if not diagnostic and learner.step>=64 and stale>=config['patience']:
                print('ROUTE9_EARLY_STOP: 全九点Validation改善なし',flush=True);break
        if not (root/'validation'/evaluation_tag(checkpoint,diagnostic,a.diagnostic_voxels)/'summary.json').exists():validation(checkpoint)
        atomic_json(root/'training_status.json',dict(updates=learner.step,requested_updates=target,training_new_Actual_encodes=used,
            stopped_by_budget=learner.step<target,seconds=time.perf_counter()-started,convergence_claimed=False,
            diagnostic_only=diagnostic,Test_used=False))
    finally:
        for env in envs.values():env.frame.close()
        if worker is not None:worker.close()


def main(argv=None):
    p=argparse.ArgumentParser();defaults=Settings().dictionary()
    p.add_argument('--run-root',type=Path);p.add_argument('--stage',choices=['setup','train','eval-one','validate','report','monitor','infer'],default='train')
    p.add_argument('--log-root','--log_root',dest='log_root',type=Path,default=LOG_ROOT)
    p.add_argument('--plot-every',type=int,default=16);p.add_argument('--no-live-plots',action='store_true')
    p.add_argument('--checkpoint',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--max-updates',type=int)
    p.add_argument('--jobs',type=int,default=3);p.add_argument('--actual-budget',type=int,default=4096);p.add_argument('--hours',type=float,default=24.)
    for name,value in defaults.items():
        if name in ('actual_budget','hours'):continue
        if name=='scopes':p.add_argument('--scopes',type=int,nargs='+',default=None)
        else:p.add_argument('--'+name.replace('_','-'),type=type(value),default=None)
    p.add_argument('--validation-mode',choices=['full','diagnostic'],default='full');p.add_argument('--diagnostic-voxels',type=float,nargs='+',default=[2.,3.])
    p.add_argument('--validation-frames',type=int);p.add_argument('--skip-initial-validation',action='store_true')
    p.add_argument('--eval-index',type=int);p.add_argument('--eval-tag');p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--voxel-size',type=float,default=2.);p.add_argument('--peak',type=float,default=1023.)
    a=p.parse_args(argv)
    if a.jobs<1 or a.hours<=0 or a.actual_budget<0:raise ValueError('jobs/hoursは正、actual-budgetは0以上')
    if a.plot_every<1:raise ValueError('plot-everyは1以上')
    if a.native_memory_mib is not None and a.native_memory_mib<1:raise ValueError('native-memory-mibは正')
    if a.max_updates is not None and a.max_updates<0:raise ValueError('max-updatesは0以上')
    if a.validation_frames is not None and a.validation_frames<1:raise ValueError('validation-framesは1以上')
    root=(a.run_root or default_run_root(a.log_root)).resolve()
    if a.stage=='infer':
        if a.checkpoint is None:
            from experiments.route9_best.release import infer_best
            infer_best(a, root)
        else:
            from .inference import infer
            infer(a)
        return
    if a.stage=='monitor':
        if a.run_root is None:raise ValueError('--stage monitorには--run-rootを指定する')
        from .monitor import TrainingMonitor
        TrainingMonitor(root,a.plot_every,not a.no_live_plots).backfill();return
    if not allowed_root(root,a.log_root):
        raise ValueError('run-rootはlog-root/YYYYMMDD/MyNetwork_train/SparsePCGC配下、または従来のindependent_experiments配下を指定する')
    protocol=setup(root,a.checkpoint if a.stage!='eval-one' and a.checkpoint else INITIAL,a.manifest)
    (root/'tmp').mkdir(exist_ok=True);os.environ['TMPDIR']=str(root/'tmp');os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
    config={k:v for k,v in defaults.items() if k not in ('actual_budget','hours','native_memory_mib')}
    if (root/'settings.json').exists():config=json.loads((root/'settings.json').read_text())
    config=dict(config)
    for name in defaults:
        if name in ('actual_budget','hours','native_memory_mib'):continue
        value=getattr(a,name)
        if value is not None:config[name]=value
    config['scopes']=list(config['scopes']);validate(config)
    if (root/'settings.json').exists() and json.loads((root/'settings.json').read_text())!=config:
        raise ValueError('設定変更は新規run-rootを使う。上限変更は--max-updatesで指定する')
    if not (root/'settings.json').exists():save_json(root/'settings.json',config)
    if a.stage=='setup':print(json.dumps(dict(train=len(protocol['train']),validation=len(protocol['validation']),excluded=protocol['excluded_training'])));return
    if a.stage=='validate':
        checkpoint=a.checkpoint or Path(json.loads((root/'last.json').read_text())['checkpoint'])
        if config.get('execution','legacy') in ('fast','streaming'):
            from .fast_worker import FastWorker
            from .streaming import evaluate as fast_evaluate
            worker=FastWorker(root/('native_validation_'+str(time.time_ns())),config['native_backend'],config['native_threads'],a.native_memory_mib)
            try:
                saved=json.loads((root/'native_contract.json').read_text())
                if saved['contract']!=worker.contract:raise ValueError('訓練とValidationのNative条件が不一致')
                fast_evaluate(root,checkpoint,protocol,config,a,worker)
            finally:worker.close()
        else:evaluate(root,checkpoint,protocol,a.jobs,a.validation_mode=='diagnostic',a.diagnostic_voxels,a.validation_frames)
    if a.stage=='eval-one' and config.get('execution','legacy') in ('fast','streaming'):
        raise ValueError('高速経路のValidationはtrain内の同一Native backendで実行する。旧CPU eval-oneとの混用は禁止')
    if a.stage=='eval-one':
        evaluate_one(root,a.checkpoint,protocol,a.eval_index,a.eval_tag,a.validation_mode=='diagnostic',a.diagnostic_voxels);return
    if a.stage=='train':
        from .monitor import TrainingMonitor,console_log
        paths=publish(root,a.log_root)
        with console_log(root):
            monitor=TrainingMonitor(root,a.plot_every,not a.no_live_plots)
            monitor.status('initializing')
            print('Route9 log: '+str(root/'monitor/console.log')+' | plots: '+str(root/'monitor'),flush=True)
            print('Route1形式の保存先: '+paths['console']+' | Episode図: '+paths['episode_plot'],flush=True)
            try:
                if config.get('execution','legacy') in ('fast','streaming'):
                    from .streaming import train as train_actions
                    train_actions(root,protocol,config,a,monitor=monitor)
                else:train(root,protocol,config,a,monitor=monitor)
            except BaseException as error:
                monitor.status('interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
                raise
            else:monitor.finish()
    from .report import report
    report(root)


if __name__=='__main__':main()
