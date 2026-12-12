"""独立出力でActual比較学習と全36点Validationを行う。旧経路は変更しない。"""
import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from utils.bdrate.io import save_json,sha256
from experiments.route9.fast_worker import FastWorker
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import sample_record,atomic_json
from experiments.route9.learning import Learner as OriginalLearner,rollout as original_rollout
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate,vector
from .learning import Learner
from .rollout import rollout

SOURCE=Path('/data/maejima/log/independent_experiments/route9_20261209_130303')
PARETO=SOURCE.parent/'route9_refine_20261209'
PARETO_REFERENCE=PARETO/'pareto/validation/000008/summary.json'
PARETO_MODEL=PARETO/'releases/4eb7cf630259/checkpoint.pth'


def preserve(source):
    repo=Path(__file__).resolve().parents[2]
    paths=[]
    for directory in ('models','experiments','utils'):
        paths += [p for p in (repo/directory).rglob('*.py') if p.is_file() and 'route9_refine' not in p.parts]
    paths += [repo/'train.py']
    paths += [source/p for p in ('steps/000000/checkpoint.pth','steps/000128/checkpoint.pth','settings.json',
                                'protocol.json','native_contract.json','best_validation.json','last.json')]
    return {str(p):sha256(p) for p in paths}


def checkpoint(root,learner,variant,config):
    folder=root/'steps'/('%06d'%learner.step);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'checkpoint.pth'
    if path.exists():return path
    p=learner.payload({}) if variant=='legacy' else learner.payload()
    p.update(refine_variant=variant,refine_config=config,
             native_contract=json.loads((SOURCE/'native_contract.json').read_text()),
             codec_condition=dict(codec='SparsePCGC',AE=0,SR=2,voxel_factors=[1,1.25,1.5,1.75,2,2.25,2.5,3,4]))
    torch.save(p,path)
    atomic_json(root/'last.json',dict(step=learner.step,checkpoint=str(path),sha256=sha256(path)))
    return path


def evaluate(root,learner,variant,protocol,config,worker,cp):
    folder=root/'validation'/cp.parent.name;folder.mkdir(parents=True,exist_ok=True)
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate());cases=[]
    settings=dict(temperature=2.,epsilon=.1,count_width=.02)
    learner.model.eval()
    try:
        for index,record in enumerate(protocol['validation']):
            target=folder/record['entry']['id'];target.mkdir(exist_ok=True)
            completed=target/'completed.json'
            if completed.exists():
                c=json.loads(completed.read_text())
                if c['checkpoint_sha256']!=sha256(cp):raise ValueError('評価checkpoint不一致')
                cases.append(c);continue
            env=FastEnvironment(root/'actual_validation'/record['entry']['id'],record,worker)
            runs=[];started=time.perf_counter()
            try:
                for v in record['entry']['voxels']:
                    p=target/('point_'+str(v)+'.json')
                    if p.exists():run=json.loads(p.read_text())
                    else:
                        with torch.no_grad():
                            if variant=='legacy':_,run,_=original_rollout(learner.model,env,v,config,settings,greedy=True)
                            else:run=rollout(learner.model,env,v,config,settings,greedy=True)[2][0]['record']
                        save_json(p,run)
                    runs.append(run)
                    print('VALIDATION',variant,learner.step,index+1,v,flush=True)
                methods=dict(Network=[x['final'] for x in runs],Root_only=[x['root_result'] for x in runs])
                c=dict(entry=record['entry'],checkpoint=str(cp),checkpoint_sha256=sha256(cp),
                       baseline=env.frame.base,methods=methods,rollouts=runs,
                       BD={name:curves(env.frame.base,points) for name,points in methods.items()},
                       new_Actual_encodes=env.actual_calls,native_contract=worker.contract,seconds=time.perf_counter()-started)
                save_json(completed,c);cases.append(c)
            finally:env.close()
        summary=aggregate(cases);score=vector(summary)
        reference=json.loads(Path(config.get('reference',SOURCE/'reference_validation.json')).read_text())['score']
        adopted=score is not None and all(score[m]<=reference[m] for m in ('d1','d2'))
        result=dict(summary=summary,score=score,reference=reference,adoption_eligible=adopted,
                    checkpoint=str(cp),checkpoint_sha256=sha256(cp),Test_used=False,
                    new_Actual_encodes=sum(c['new_Actual_encodes'] for c in cases))
        atomic_json(folder/'summary.json',result)
        if adopted:
            best=root/'best_validation.json';old=json.loads(best.read_text()) if best.exists() else None
            if old is None or all(score[m]<=old['score'][m] for m in ('d1','d2')):atomic_json(best,result)
        print('VALIDATION_SUMMARY',variant,learner.step,json.dumps(result),flush=True)
        return result
    finally:
        learner.model.train();torch.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--variant',choices=['legacy','frozen','split','paired','candidate'],required=True)
    p.add_argument('--updates',type=int,default=16);p.add_argument('--evaluation-budget',type=int,default=64)
    p.add_argument('--seed',type=int,default=938);p.add_argument('--hours',type=float,default=.5)
    p.add_argument('--stage',choices=['train','validate'],default='train')
    p.add_argument('--reward-mode',choices=['worst','joint'])
    p.add_argument('--anchor-beta',type=float);p.add_argument('--anchor-limit',type=float)
    p.add_argument('--branches',type=int,choices=[1,2])
    p.add_argument('--candidate-mode',choices=['legacy','aggregate','amount','coverage'])
    p.add_argument('--from-pareto',action='store_true')
    p.add_argument('--coverage-centers',type=int,default=6)
    p.add_argument('--coverage-guide',action='store_true')
    p.add_argument('--dispersed-prune',action='store_true')
    p.add_argument('--dispersed-scopes',type=int,nargs='+')
    p.add_argument('--stratified-dispersion',action='store_true')
    p.add_argument('--small-count-moves',action='store_true')
    p.add_argument('--greedy-frozen-root',action='store_true')
    p.add_argument('--decisions',type=int,choices=[2,3,4])
    p.add_argument('--diagnostic-only',action='store_true',help='学習のみ。正式Validationは後でstage validateを指定')
    p.add_argument('--curriculum-mode',choices=['legacy','success'])
    p.add_argument('--root-reward',choices=['standard','relative_pareto'])
    p.add_argument('--follow-reward',choices=['standard','relative_pareto'])
    a=p.parse_args();torch.set_num_threads(2);root=a.root;root.mkdir(parents=True,exist_ok=True)
    if not (root/'implementation.json').exists():
        save_json(root/'implementation.json',{str(p):sha256(p) for p in Path(__file__).parent.glob('*.py')})
    config=json.loads((SOURCE/'settings.json').read_text());config.update(seed=a.seed,freeze_root=a.variant=='frozen',
        branches=2 if a.variant in ('paired','candidate') else 1,reward_mode='joint' if a.variant in ('split','paired','candidate') else 'worst',
        anchor_beta=.1,anchor_limit=.005,candidate_mode='aggregate' if a.variant=='candidate' else 'legacy')
    for key in ('reward_mode','anchor_beta','anchor_limit','branches','candidate_mode','curriculum_mode','root_reward','follow_reward'):
        if getattr(a,key) is not None:config[key]=getattr(a,key)
    protocol=json.loads((SOURCE/'protocol.json').read_text());initial=SOURCE/'steps/000000/checkpoint.pth'
    if a.from_pareto:
        if a.variant=='legacy':p.error('Pareto checkpointには分離Actorが必要です')
        initial=PARETO_MODEL
        config['reference']=str(PARETO_REFERENCE)
        if sha256(initial)!=json.loads((PARETO/'report/released_model.json').read_text())['sha256']:
            raise ValueError('保護済みPareto checkpointのhashが不一致')
    if a.decisions is not None:config['max_decisions']=a.decisions
    if config['candidate_mode'] in ('amount','coverage'):
        if a.variant=='legacy' or a.coverage_centers<1:p.error('分離Actorと1以上の位置候補数が必要です')
        config.update(coverage_centers=a.coverage_centers,coverage_scopes=[1,4,16])
    if a.coverage_guide:
        if config['candidate_mode']!='coverage':p.error('--coverage-guideにはcoverageモードが必要です')
        config['coverage_guide']=True
    if a.dispersed_prune:
        if config['candidate_mode']!='coverage':p.error('--dispersed-pruneにはcoverageモードが必要です')
        config['dispersed_prune']=True
    if a.dispersed_scopes is not None:
        if not a.dispersed_prune or any(size<2 for size in a.dispersed_scopes):p.error('分散Pruneと2以上のセル数が必要です')
        config['dispersed_scopes']=sorted(set(a.dispersed_scopes))
    if a.small_count_moves:
        if config['candidate_mode'] not in ('amount','coverage'):p.error('細かいCount補正にはamountまたはcoverageモードが必要です')
        config['small_count_moves']=True
    if a.greedy_frozen_root:
        if not config['freeze_root'] or a.variant=='legacy':p.error('固定Rootの決定的実行にはfrozen方式が必要です')
        config['greedy_frozen_root']=True
    if a.stratified_dispersion:
        if not a.dispersed_prune or config['max_decisions']!=2 or config['branches']!=2 or not config['freeze_root']:
            p.error('層別探索には分散Prune・固定Root・後続1判断と2枝が必要です')
        config['stratified_dispersion']=True
    if not (root/'protected.json').exists():
        save_json(root/'protected.json',preserve(SOURCE));save_json(root/'config.json',config)
        save_json(root/'protocol.json',protocol);save_json(root/'references.json',dict(initial=str(initial),initial_sha256=sha256(initial),
            trained128=str(SOURCE/'steps/000128/checkpoint.pth'),trained128_sha256=sha256(SOURCE/'steps/000128/checkpoint.pth'),
            reference=json.loads(Path(config.get('reference',SOURCE/'reference_validation.json')).read_text()),same_validation=True))
    elif json.loads((root/'config.json').read_text())!=config:raise ValueError('既存実験の設定変更は禁止')
    learner=OriginalLearner(initial,config) if a.variant=='legacy' else Learner(initial,config)
    last=root/'last.json'
    if last.exists():
        pointer=json.loads(last.read_text());cp=Path(pointer['checkpoint'])
        if sha256(cp)!=pointer['sha256']:raise ValueError('再開hash不一致')
        payload=torch.load(cp,map_location='cpu');learner.resume(payload)
    else:cp=checkpoint(root,learner,a.variant,config)
    records=[json.loads(x.read_text()) for x in sorted((root/'steps').glob('*/measurement.json'))]
    used=sum(x['score_calls'] for x in records);worker=None;envs={};started=time.perf_counter()
    try:
        worker=FastWorker(root/('native_'+str(time.time_ns())),backend='auto',threads=2)
        old_contract=json.loads((SOURCE/'native_contract.json').read_text())['contract']
        if worker.contract!=old_contract:raise ValueError('旧ValidationとのNative条件不一致')
        atomic_json(root/'native_contract.json',worker.info)
        while a.stage=='train' and learner.step<a.updates and time.perf_counter()-started<a.hours*3600:
            maximum=1+config['branches']*(config['max_decisions']-1)+int(config.get('root_reward')=='relative_pareto')
            if used+maximum>a.evaluation_budget:break
            record,v=sample_record(protocol,learner.step,config['seed']);key=record['entry']['id']
            if key not in envs:envs[key]=FastEnvironment(root/'actual'/key,record,worker)
            env=envs[key];t=time.perf_counter();calls=env.actual_calls
            print('TRAIN_START',a.variant,learner.step+1,record['entry']['id'],v,flush=True)
            if a.variant=='legacy':
                run=original_rollout(learner.model,env,v,config,learner.curriculum.settings(),learner.baseline)
                metrics=learner.update(run);runs=[run[1]]
            else:
                rt,info,branches,probe=rollout(learner.model,env,v,config,learner.curriculum.settings(),reference_model=learner.anchor)
                metrics=learner.update(rt,info,branches,probe,env.entry['dataset']);runs=[x['record'] for x in branches]
            if any(x['status']!='ok' or x.get('strict_status','ok')!='ok'
                   for values in curves(env.frame.base,env.frame.base).values() for x in values.values()):
                raise ValueError('訓練GT九点がstrict-invalid。更新結果を採用しない')
            score_calls=sum(len(x['actions']) for x in runs)-(len(runs)-1)+int(config.get('root_reward')=='relative_pareto')
            used+=score_calls
            metrics.update(seconds=time.perf_counter()-t,new_Actual_encodes=env.actual_calls-calls)
            cp=checkpoint(root,learner,a.variant,config)
            out=dict(update=learner.step,metric=metrics,rollouts=runs,score_calls=score_calls,used_score_calls=used)
            save_json(cp.parent/'measurement.json',out)
            print('TRAIN_DONE',a.variant,learner.step,'calls',used,'seconds',round(metrics['seconds'],3),
                  'reward',sum(x['final_reward'] for x in runs)/len(runs),flush=True)
        result=None if a.diagnostic_only else evaluate(root,learner,a.variant,protocol,config,worker,cp)
        protected=json.loads((root/'protected.json').read_text());changed=[s for s,h in protected.items() if sha256(s)!=h]
        atomic_json(root/'status.json',dict(updates=learner.step,score_calls=used,seconds=time.perf_counter()-started,
            protected_files=len(protected),changed=changed,validation=result['score'] if result else None,
            adoption_eligible=result['adoption_eligible'] if result else False))
        if changed:raise RuntimeError('保護対象の変更: '+str(changed[:5]))
    finally:
        for env in envs.values():env.close()
        if worker:worker.close()


if __name__=='__main__':main()
