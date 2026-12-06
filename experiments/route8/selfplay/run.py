"""自己探索の比較学習、Actual Validation、凍結、独立Testを順に実施する。"""
import argparse,json,time,sys,os,shutil,random,hashlib,re
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from utils.bdrate.io import save_json,sha256
from experiments.route8.selfplay.environment import Environment
from experiments.route8.selfplay.learning import Learner,rollout,restore
from experiments.route8.selfplay.probe import OLD
from experiments.route8.rd import curves

def setup(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if(root/'manifest.json').exists() and not(root/'protocol.json').exists():
        raise ValueError('旧蒸留run-rootへ自己探索結果を追記しない。--route8-mode legacyか新しいrun-rootを指定する')
    if(root/'protocol.json').exists():return json.loads((root/'protocol.json').read_text())
    records=json.loads((OLD/'registry.json').read_text());train=[r for r in records if r['entry']['role'] in ('train_cached','train_additional','train_mixed','adapt_train')]
    val=[r for r in records if r['entry']['role'] in ('validation_8i','validation_mixed','adapt_validation')]
    source=Path(__file__).resolve().parents[3];seen=set()
    pattern=re.compile(r'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}')
    for folder in [source/'experiments',Path('/data/maejima/log/independent_experiments')]:
        for parent,dirs,files in os.walk(folder):
            dirs[:]=[d for d in dirs if d not in ('frames','actual','actual_repaired','source_snapshot','source_before','source_frozen_before_report_fix','codec','cache','features','__pycache__') and not d.startswith(('worker_','GT_worker_'))]
            for name in files:
                if not any(s in name for s in ('split','manifest','test_inputs','final_completed','protocol','REPORT','FINAL_ANALYSIS')):continue
                p=Path(parent)/name
                if p.suffix not in ('.json','.txt','.md') or p.stat().st_size>2*1024**2:continue
                seen.update(pattern.findall(p.read_text(errors='ignore')))
    original=Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
    seen.update(pattern.findall(original.read_text()))
    for r in records:seen.add(Path(r['entry']['source']).stem)
    from experiments.route8.adapter import entry
    tests=[];data=Path('/data/maejima/data/ground')
    for seq in ('longdress','loot','redandblack','soldier'):
        p=next(p for p in reversed(sorted((data/'8i'/seq).glob('*.ply'))) if p.stem not in seen)
        e=entry(p,'8i',seq,'self_test',1023.,1.);tests.append(dict(entry=e,folder=str(root/'test_observations'/e['id']),reuse=None));seen.add(p.stem)
    for ds,seq,index in [('MVUB','sarah',153),('UVG','FlowerWave',199)]:
        p=sorted((data/ds/seq).glob('*.ply'))[index]
        if any(r['entry']['source']==str(p) for r in records):raise ValueError('既露出の外部Test候補')
        e=entry(p,ds,seq,'self_test',511.,1.);tests.append(dict(entry=e,folder=str(root/'test_observations'/e['id']),reuse=None))
    d=dict(schema='route8_self_actual_v1',created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        initial=str(OLD/'best_policy.pth'),initial_sha256=sha256(OLD/'best_policy.pth'),train=train,validation=val,test=tests,
        max_actions=3,temperature=2.,epsilon=.10,entropy_coefficient=.0001,
        objectives='Actual physical bits and Original GT MPEG D1/D2 only; natural-log worst matched rate',
        outside_support='endpoint rate + absolute quality distance / measured GT PSNR span; no extrapolation',
        selection='dataset-balanced worst(D1,D2) Actual Akima all-nine validation; strict-invalid external raw diagnostic retained',
        test_limitations='same-series frame holdout; saved manifest/report exposure audit, not exhaustive historical or Native-pretraining independence guarantee',
        hypotheses=[dict(name='prefix',baseline='Actual prefix reward, action-independent before next action',network='one Actor, no trainable Critic'),
            dict(name='critic',baseline='prefix + learned state-only residual, detached for Actor',network='same Actor plus 2241-parameter baseline')])
    save_json(root/'protocol.json',d)
    protected={}
    for folder in ('models/route6','models/route7','models/route8','experiments/route7_distill','experiments/route8'):
        for p in Path(folder).rglob('*.py'):
            if 'selfplay' not in p.parts and p.name not in ('self_policy.py','entry.py'):protected[str(p)]=sha256(p)
    for key in json.loads((OLD/'protected_before.json').read_text())['code_sha256']:
        p=Path(key)
        if p.is_file():protected[key]=sha256(p)
    protected[str(OLD/'best_policy.pth')]=sha256(OLD/'best_policy.pth')
    save_json(root/'protected.json',protected);return d

def get_env(root,record,envs,worker):
    key=record['entry']['id']
    if key not in envs:envs[key]=Environment(root/'actual'/key,record)
    env=envs[key]
    if worker is not None:env.worker=worker
    return env

def train_to(root,name,updates,mode,config,batch=4):
    folder=root/'training'/name;folder.mkdir(parents=True,exist_ok=True);last=folder/'last.pth'
    learner=Learner(config['initial'],mode);envs={};worker=None
    if last.exists():learner.resume(last)
    learner.model.root_grid=config.get('root_grid','novel')
    groups={ds:[r for r in config['train'] if r['entry']['dataset']==ds] for ds in ('8i','MVUB','UVG')}
    history=folder/'history.jsonl'
    try:
        while learner.step<updates:
            step=learner.step;rolls=[];started=time.perf_counter();calls_before=sum(e.actual_calls for e in envs.values())
            for j in range(batch):
                k=step*batch+j;ds=('8i','MVUB','UVG')[k%3];record=groups[ds][(k//3)%len(groups[ds])]
                env=get_env(root,record,envs,worker);v=record['entry']['voxels'][(k*7+k//len(config['train']))%9]
                run=rollout(learner.model,env,v,config['max_actions']);rolls.append(run)
                if worker is None and env.worker is not None:worker=env.worker
            metric=learner.update(rolls);metric['seconds']=time.perf_counter()-started
            metric['new_Actual_encodes']=sum(e.actual_calls for e in envs.values())-calls_before
            with history.open('a') as f:f.write(json.dumps(dict(metric=metric,rollouts=[r for _,r in rolls]))+'\n')
            learner.save(last,config);learner.save(folder/('step_%06d.pth'%learner.step),config)
            print('SELF_UPDATE',name,json.dumps(metric),flush=True)
    finally:
        for env in envs.values():env.frame.close()
        if worker is not None:worker.close()
    return last

def evaluate_one(root,checkpoint,record,name):
    folder=root/'evaluations'/name/record['entry']['id'];folder.mkdir(parents=True,exist_ok=True)
    completed=folder/'completed.json'
    if completed.exists():
        d=json.loads(completed.read_text())
        if d['checkpoint_sha256']!=sha256(checkpoint):raise ValueError('評価cacheの重み不一致')
        return d
    model,cp=restore(checkpoint);env=Environment(root/'actual'/record['entry']['id'],record);mine=[];audits=[]
    try:
        for v in record['entry']['voxels']:
            p=folder/('point_'+str(v)+'.json')
            if p.exists():d=json.loads(p.read_text())
            else:
                with torch.no_grad():_,d=rollout(model,env,v,cp['config']['max_actions'],True)
                d['checkpoint_sha256']=sha256(checkpoint);d['quality_used_for_selection']=False;save_json(p,d)
            mine.append(d['final']);audits.append(d)
            print('SELF_EVAL',name,record['entry']['id'],v,d['final_reward'],flush=True)
        env.frame.prepare();base=env.frame.base
        d=dict(entry=record['entry'],checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),baseline=base,
            methods=dict(Self_Network=mine),BD=dict(Self_Network=curves(base,mine)),rollouts=audits)
        save_json(completed,d);return d
    finally:env.close()

def evaluate_group(root,checkpoint,records,name,jobs=2):
    from concurrent.futures import ThreadPoolExecutor
    def invoke(i):
        import subprocess
        folder=root/'jobs';folder.mkdir(exist_ok=True)
        with(folder/(name+'_'+str(i)+'.txt')).open('a') as handle:
            command=[sys.executable,'-B','-m','experiments.route8.selfplay.run','--run-root',str(root),'--stage','eval-one',
                '--checkpoint',str(checkpoint),'--group',name,'--index',str(i),'--role','test' if records==json.loads((root/'protocol.json').read_text())['test'] else 'validation']
            p=subprocess.run(command,stdout=handle,stderr=handle,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'))
            if p.returncode:raise RuntimeError('Actual評価失敗: '+str(folder/(name+'_'+str(i)+'.txt')))
        return json.loads((root/'evaluations'/name/records[i]['entry']['id']/'completed.json').read_text())
    with ThreadPoolExecutor(max_workers=jobs) as pool:results=list(pool.map(invoke,range(len(records))))
    from experiments.route8.evaluate import aggregate
    summary=aggregate(results);path=root/'evaluations'/name/'summary.json'
    if not path.exists():save_json(path,summary)
    elif json.loads(path.read_text())!=summary:raise ValueError('同じ評価の再集計結果が不一致')
    return summary

def criterion(summary):
    groups={}
    for r in summary:
        if r['interpolator']=='akima':
            if r['BD_percent'] is None:return float('inf')
            groups.setdefault(r['dataset'],[]).append(r['BD_percent'])
    return float(np.mean([max(v) for v in groups.values()]))

def train(root,config,jobs,hours):
    if(root/'training_done.json').exists():return
    if(root/'frozen.json').exists():raise ValueError('独立Test凍結後は再学習しない')
    started=time.perf_counter();selection=root/'selection.json'
    initial=root/'initial.pth'
    if not initial.exists():Learner(config['initial']).save(initial,config)
    summaries={};best=initial;best_value=criterion(evaluate_group(root,initial,config['validation'],'initial',jobs))
    for name in ('prefix','critic'):
        checkpoint=train_to(root,name,6,name,config,batch=2)
        fixed=root/('screen_'+name+'.pth')
        if not fixed.exists():shutil.copy2(checkpoint,fixed)
        summaries[name]=evaluate_group(root,fixed,config['validation'],'screen_'+name,jobs)
    mode=min(summaries,key=lambda n:criterion(summaries[n]));name=mode
    if selection.exists():
        prior=json.loads(selection.read_text());best=Path(prior['checkpoint']);best_value=float(prior['criterion'])
    for n,s in summaries.items():
        val=criterion(s)
        if val<best_value:best=root/('screen_'+n+'.pth');best_value=val
    stale=0;target=30
    if selection.exists():
        prior=json.loads(selection.read_text());target=max(target,prior.get('latest_updates',6)+24);stale=prior.get('stale',0)
    while time.perf_counter()-started<hours*3600:
        checkpoint=train_to(root,name,target,name,config,batch=4)
        fixed=root/('candidate_%06d.pth'%target)
        if not fixed.exists():shutil.copy2(checkpoint,fixed)
        summary=evaluate_group(root,fixed,config['validation'],'update_%06d'%target,jobs);v=criterion(summary)
        improved=v<best_value
        if improved:best=fixed;best_value=v;stale=0
        else:stale+=1
        decision=dict(checkpoint=str(best),criterion=best_value,mode=mode,latest_updates=target,
            latest_criterion=v,stale=stale,strict_selection='Actual fixed Validation only; no Test used',screen=summaries)
        journal=root/'selection_history';journal.mkdir(exist_ok=True);record=journal/('%06d.json'%target)
        if not record.exists():save_json(record,decision)
        temporary=root/('selection_'+str(time.time_ns())+'.tmp.json');save_json(temporary,decision);temporary.replace(selection)
        print('SELF_VALIDATION',target,v,'best',best_value,'stale',stale,flush=True)
        if stale>=2 or target>=222:break
        target+=24
    if not selection.exists():save_json(selection,dict(checkpoint=str(best),criterion=best_value,mode=mode,screen=summaries))
    copied=root/'best_policy.pth'
    if not copied.exists():shutil.copy2(best,copied)
    save_json(root/'training_done.json',dict(selected=str(best),criterion=best_value,elapsed_seconds=time.perf_counter()-started,
        stop_reason='two validation blocks without gain, update guard, or time budget; no Test used'))

def prepare_test(root,record):
    from experiments.route8.frame import Frame
    frame=Frame(record['folder'],record['entry'])
    try:
        for v in record['entry']['voxels']:frame.inputs(v)
    finally:frame.close()

def select_trained(root):
    path=root/'trained_selection.json'
    if path.exists():return json.loads(path.read_text())
    candidates=[]
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        name=p.parent.name
        if name.startswith('screen_'):cp=root/(name+'.pth')
        elif name.startswith('update_'):cp=root/('candidate_'+name.split('_',1)[1]+'.pth')
        else:continue
        d=torch.load(cp,map_location='cpu')
        if d['step']<=0:continue
        value=criterion(json.loads(p.read_text()))
        candidates.append(dict(checkpoint=str(cp),criterion=value,updates=d['step'],mode=d['mode'],validation=str(p)))
    if not candidates:raise RuntimeError('Actual更新したcheckpointのValidationがない')
    best=min(candidates,key=lambda d:(d['criterion'],d['mode']!='prefix',d['updates']))
    destination=root/'best_trained_policy.pth'
    if not destination.exists():shutil.copy2(best['checkpoint'],destination)
    initial_value=criterion(json.loads((root/'evaluations/initial/summary.json').read_text()))
    result=dict(best,output=str(destination),initial_criterion=initial_value,beats_initial=best['criterion']<initial_value,
        rule='updated checkpoints only, fixed Actual Validation; preserve best seed-or-policy separately; no Test used',candidates=candidates)
    save_json(path,result);return result

def test(root,config,jobs):
    trained=select_trained(root);checkpoint=Path(trained['output'])
    frozen=root/'frozen.json'
    if not frozen.exists():
        paths=list(Path('experiments/route8/selfplay').glob('*.py'))+[Path('models/route8/self_policy.py'),root/'best_policy.pth',checkpoint,root/'initial.pth',root/'trained_selection.json',root/'protocol.json',root/'selection.json']
        save_json(frozen,dict(sha256={str(p):sha256(p) for p in paths},test_policy='one-time fixed comparisons; no retuning'))
    for p,h in json.loads(frozen.read_text())['sha256'].items():
        if sha256(p)!=h:raise ValueError('Test凍結違反: '+p)
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    def stage_one(stage,i):
        folder=root/'jobs';folder.mkdir(exist_ok=True)
        with(folder/(stage+'_'+str(i)+'.txt')).open('a') as handle:
            command=[sys.executable,'-B','-m','experiments.route8.selfplay.run','--run-root',str(root),'--stage',stage,'--index',str(i)]
            result=subprocess.run(command,stdout=handle,stderr=handle,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'))
            if result.returncode:raise RuntimeError('独立Test処理失敗: '+stage+' '+str(i))
    with ThreadPoolExecutor(max_workers=jobs) as pool:list(pool.map(lambda i:stage_one('prepare-test',i),range(len(config['test']))))
    evaluate_group(root,checkpoint,config['test'],'test',jobs)
    evaluate_group(root,root/'initial.pth',config['test'],'seed_test',jobs)
    # 自己方策の判断を保存した後に、旧方式とTeacherを同じ新Testで比較する。
    from experiments.route8.evaluate import evaluate_frame,aggregate
    with ThreadPoolExecutor(max_workers=jobs) as pool:list(pool.map(lambda i:stage_one('control-one',i),range(len(config['test']))))
    results=[json.loads((root/'controls'/r['entry']['id']/'completed.json').read_text()) for r in config['test']]
    summary=aggregate(results);path=root/'controls/summary.json'
    if not path.exists():save_json(path,summary)
    elif json.loads(path.read_text())!=summary:raise ValueError('凍結した比較集計の再計算が不一致')
    from experiments.route8.selfplay.report import decoder_check
    decoder_check(root)

def main():
    p=argparse.ArgumentParser();p.add_argument('--test_route',default='8');p.add_argument('--run-root',type=Path)
    p.add_argument('--stage',choices=['all','setup','train','test','report','status','eval-one','prepare-test','control-one'],default='all')
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--hours',type=float,default=3.)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--group');p.add_argument('--index',type=int);p.add_argument('--role',default='validation')
    a=p.parse_args();root=a.run_root or Path('/data/maejima/log/independent_experiments')/('route8_self_'+datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S'))
    config=setup(root)
    if a.stage=='prepare-test':prepare_test(root,config['test'][a.index]);return
    if a.stage=='control-one':
        from experiments.route8.evaluate import evaluate_frame
        r=config['test'][a.index];evaluate_frame(root,r,config['initial'],root/'controls'/r['entry']['id'],True,2);return
    if a.stage=='eval-one':evaluate_one(root,a.checkpoint,config[a.role][a.index],a.group);return
    if a.stage=='status':print(json.dumps(dict(root=str(root),selection=(root/'selection.json').exists(),frozen=(root/'frozen.json').exists(),report=(root/'report/REPORT.txt').exists())));return
    if a.stage in ('all','train'):train(root,config,a.jobs,a.hours)
    if a.stage in ('all','test'):test(root,config,a.jobs)
    if a.stage in ('all','report'):
        from experiments.route8.selfplay.report import report
        report(root)

if __name__=='__main__':main()
