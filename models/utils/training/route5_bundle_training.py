"""少数構造Bundleと条件付き比較方策の明示CLI。旧経路の計算を変更しない。"""
import argparse
import json
import os
from pathlib import Path
import random
import resource
import shutil
import time
import traceback

import numpy as np
import torch

from ...modules.route5_bundle_policy import BundleEditingPolicy
from .route5_bundle_runtime import BundleFrameStore,BundleLearner,evaluate_action,save_checkpoint,load_checkpoint
from .route5_x2_training import default_split
from ..loss.conditional_rd_metrics import measure
from utils.bdrate.io import save_json,sha256
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.route5_actual import default_settings,ROOT


def fresh(config):
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    model=BundleEditingPolicy();return model,BundleLearner(model,config),torch.Generator().manual_seed(config['seed'])


def draw(frame,model,encoded,codec,folder,config,generator,allocation=None,greedy=False,decode=False,force_encode=False):
    seed=0 if greedy else int(torch.randint(0,2**31-1,(1,),generator=generator))
    action=model.plan(encoded,frame['bundle_catalogue'],generator,seed,allocation,config['max_ratio'],greedy,config['pool_size'],config.get('native_coverage',False))
    record,actual=evaluate_action(frame,action,encoded,codec,folder,config,decode,force_encode)
    return action,record,actual


def optimizer_step(frame,model,learner,generator,codec,folder,config,method,force_encode=False):
    folder.mkdir();start=time.perf_counter();encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
    allocation=model.allocation(encoded,frame['universe'],generator,config['max_ratio']);actions=[];records=[]
    for view in range(2 if method=='conditional'else 1):
        action,record,unused=draw(frame,model,encoded,codec,folder/('view_%d'%view),config,generator,allocation,force_encode=force_encode)
        actions.append(action);records.append(record)
    metrics,raw=learner.update(actions,records,frame['identity'],diagnose=learner.step%8==0)
    record=dict(step=learner.step,method=method,views=records,learning=metrics,seconds=time.perf_counter()-start,
        CPU_HWM_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    save_json(folder/'update.json',record);return record,raw


def validation(store,model,codec,root,config,sources,loop_candidates=0):
    root.mkdir();rows=[];model.eval();metric_cache={};generator=torch.Generator().manual_seed(931)
    for i,source in enumerate(sources):
        started=time.perf_counter();initial_calls=codec.actual_calls;frame=store.get(source);preparation=time.perf_counter()-started
        baseline_calls=codec.actual_calls-initial_calls
        folder=root/('frame_%02d'%i);folder.mkdir();selection_started=time.perf_counter();calls=codec.actual_calls
        with torch.no_grad():
            encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
            unused,greedy,ga=draw(frame,model,encoded,codec,folder/'greedy',config,generator,greedy=True,decode=True)
            measured=[dict(label='greedy',record=greedy,actual=ga)]
            if loop_candidates:
                candidates=[dict(label='Keep',record=dict(objective=0.,rate_percent=0.,CD=0.,operations=dict(Add=0,Prune=0)),actual=frame['actual'])]
                candidates.append(dict(label='greedy',record=greedy,actual=ga))
                for j in range(max(0,loop_candidates-1)):
                    unused,r,a=draw(frame,model,encoded,codec,folder/('candidate_%02d'%j),config,generator,decode=True)
                    candidates.append(dict(label='sample_%d'%j,record=r,actual=a))
                chosen=min(candidates,key=lambda v:v['record']['objective'])
                measured.append(dict(label='codec_in_loop',record=chosen['record'],actual=chosen['actual'],selected=chosen['label']))
                save_json(folder/'encoder_selection.json',dict(selection='min(3*ActualRate+150*edited_CD), Keep含む',
                    selected=chosen['label'],candidate_count=loop_candidates+1,candidates=[dict(label=c['label'],record=c['record'])for c in candidates],
                    decoder_inputs='選択されたmain/side/Codec重みのみ。元GT/候補番号/NN/編集Planは不要。',additional_selection_bits=0))
        selection_seconds=time.perf_counter()-selection_started;metric_started=time.perf_counter()
        quality={}
        for name,a in [('GT',frame['actual'])]+[(c['label'],c['actual'])for c in measured]:
            identity=a['decoded_path']
            if identity not in metric_cache:
                d=folder/name;d.mkdir()
                metric_cache[identity]=measure(None,dict(conditional_gt=source,output_dir=str(d),conditional_settings=dict(
                    rd_pc_error=config['pc_error'],rd_cache=str(store.root/'normals'),resolution=1023.,rd_metric_threads=1)),frame['reference'],identity)
            quality[name]=metric_cache[identity]
        row=dict(source=source,measurements=measured,quality=quality,seconds=time.perf_counter()-started,
            Actual_new_encodes=codec.actual_calls-initial_calls,additional_plan_encodes=codec.actual_calls-calls,
            GT_baseline_reused=baseline_calls==0,logical_GT_encode_count_for_uncached_input=1,
            preparation_seconds=preparation,selection_seconds=selection_seconds,metric_seconds=time.perf_counter()-metric_started)
        save_json(folder/'validation.json',row);rows.append(row)
    summary=dict(rows=rows,statistics={})
    for label in ['greedy']+(['codec_in_loop']if loop_candidates else[]):
        selected=[next(c for c in r['measurements']if c['label']==label)for r in rows]
        summary['statistics'][label]=dict(mean_rate=float(np.mean([c['record']['rate_percent']for c in selected])),
            mean_CD=float(np.mean([c['record']['CD']for c in selected])),mean_objective=float(np.mean([c['record']['objective']for c in selected])),
            D1_delta=float(np.mean([r['quality'][label]['sparsepcgc_decoded_d1_psnr']-r['quality']['GT']['sparsepcgc_decoded_d1_psnr']for r in rows])),
            D2_delta=float(np.mean([r['quality'][label]['sparsepcgc_decoded_d2_psnr']-r['quality']['GT']['sparsepcgc_decoded_d2_psnr']for r in rows])))
    save_json(root/'summary.json',summary);model.train();return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--test_route',type=int,required=True);p.add_argument('--route5-design',choices=['bundles'],required=True)
    p.add_argument('--route5-mode',choices=['compare','train','validate'],required=True)
    p.add_argument('--route5-output',type=Path,required=True);p.add_argument('--route5-steps',type=int,default=128)
    p.add_argument('--route5-method',choices=['single','conditional'],default='conditional')
    p.add_argument('--route5-actual-budget',type=int,default=16);p.add_argument('--route5-checkpoint',type=Path);p.add_argument('--route5-resume',type=Path)
    p.add_argument('--route5-reuse-frames',type=Path,nargs='*',default=[]);p.add_argument('--route5-split',type=Path)
    p.add_argument('--route5-seed',type=int,default=42);p.add_argument('--route5-pool-size',type=int,default=16)
    p.add_argument('--route5-max-ratio',type=float,default=.006);p.add_argument('--route5-loop-candidates',type=int,default=0)
    p.add_argument('--route5-native-coverage',action='store_true',help='一様候補を残し、Native確率帯の候補被覆も追加。Actual改善を仮定しない')
    p.add_argument('--route5-force-encode',action='store_true',help='Actual予算の対照比較用。Keepも同一入力の符号化対照を行う')
    args=p.parse_args(argv)
    if args.test_route!=5 or args.route5_steps>128 or args.route5_steps<1:p.error('明示Route5、最大128更新のみ')
    if args.route5_actual_budget<2 or args.route5_actual_budget%2:p.error('比較Actual数は正の偶数')
    root=args.route5_output.resolve();root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    split=json.loads(args.route5_split.read_text())if args.route5_split else default_split()
    sets=[set(split[k])for k in ('train','validation','test')]
    if any(sets[i]&sets[j]for i in range(3)for j in range(i)):raise ValueError('データ分割の重複')
    config=dict(seed=args.route5_seed,lr=3e-4,w_rate=3.,w_cd=150.,clip=1.,max_ratio=args.route5_max_ratio,pool_size=args.route5_pool_size,
        condition=dict(voxel_size=1.,AE=0,SR=2),design='bundles',method=args.route5_method,native_coverage=args.route5_native_coverage,
        pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',native_weights={k:sha256(v)for k,v in default_settings().items()if k.endswith('checkpoint')})
    model,learner,generator=fresh(config)
    if args.route5_resume:
        saved=load_checkpoint(args.route5_resume,model,learner,generator)
        previous=dict(saved['config']);previous.setdefault('native_coverage',False)
        if previous!=config or saved['split']!=split:raise ValueError('再開条件不一致')
    elif args.route5_checkpoint:
        saved=load_checkpoint(args.route5_checkpoint,model);config=saved['config']
    if args.route5_mode=='validate'and not args.route5_checkpoint:p.error('validateにはcheckpointが必要')
    if args.route5_mode=='train'and learner.step+args.route5_steps>128:p.error('再開後も合計128更新以内に指定する')
    save_json(root/'config.json',dict(config=config,split=split,arguments=vars(args),input_sha256={s:sha256(s)for k in split for s in split[k]},
        selection='比較は同Actual回数。Validationと負Rate発見・更新後方策を確認し、分散だけで採用しない。Testで調整しない。'))
    for source in ['models/modules/route5_bundle_policy.py','models/utils/pointcloud/route5_bundles.py','models/utils/training/route5_bundle_runtime.py','models/utils/training/route5_bundle_training.py']:
        target=root/'source_snapshot'/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/source,target)
    codec=None
    try:
        codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
        if config['native_weights']!=codec.fingerprint:raise ValueError('checkpointのNative重みと現在のCodecが不一致')
        save_json(root/'worker_process.json',dict(worker_pid=codec.process.pid,parent_pid=os.getpid()))
        store=BundleFrameStore(root/'frames',model,codec,args.route5_reuse_frames)
        if args.route5_mode=='compare':
            results={}
            for method,views in [('single',1),('conditional',2)]:
                m,l,g=fresh(dict(config,method=method));folder=root/method;folder.mkdir();rows=[];grads=[];before=codec.actual_calls
                for i in range(args.route5_actual_budget//views):
                    # 各frameに2 Actualを割当て、方法間のframe出現数を揃える。
                    source=split['train'][(i*views//2)%len(split['train'])]
                    row,raw=optimizer_step(store.get(source),m,l,g,codec,folder/('step_%03d'%(i+1)),config,method,True)
                    rows.append(row);grads.append(raw)
                    print('COMPARE',method,i+1,[v['rate_percent']for v in row['views']],flush=True)
                actual=codec.actual_calls-before
                if actual!=args.route5_actual_budget:raise RuntimeError('比較Actual回数が不一致')
                state=folder/'checkpoint.pth';save_checkpoint(state,m,l,g,dict(config,method=method),split)
                val=validation(store,m,codec,folder/'validation',config,split['validation'],args.route5_loop_candidates)
                vectors=np.stack(grads);np.savez_compressed(folder/'gradients.npz',vectors=vectors)
                result=dict(Actual_training_encodes=actual,updates=l.step,records=rows,validation=val['statistics'],
                    gradient_trace_variance=float(np.var(vectors,axis=0,ddof=1).sum()),
                    negative_fraction=float(np.mean([v['rate_percent']<0 for r in rows for v in r['views']])),checkpoint=str(state))
                save_json(folder/'comparison.json',result);results[method]=result
            save_json(root/'comparison.json',results)
        elif args.route5_mode=='validate':
            validation(store,model,codec,root/'validation',config,split['validation'],args.route5_loop_candidates)
        else:
            initial=validation(store,model,codec,root/'validation_initial',config,split['validation'])
            best=initial['statistics']['greedy']['mean_objective'];best_path=root/('checkpoint_%06d.pth'%learner.step)
            save_checkpoint(best_path,model,learner,generator,config,split);history=[]
            with(root/'steps.jsonl').open('x')as journal:
                for iteration in range(args.route5_steps):
                    source=split['train'][learner.step%len(split['train'])]
                    row,raw=optimizer_step(store.get(source),model,learner,generator,codec,root/('step_%06d'%(learner.step+1)),config,args.route5_method,args.route5_force_encode)
                    journal.write(json.dumps(row)+'\n');journal.flush()
                    path=root/('checkpoint_%06d.pth'%learner.step);save_checkpoint(path,model,learner,generator,config,split)
                    print('STEP',learner.step,[round(v['rate_percent'],6)for v in row['views']],'decisions',[v['decisions']for v in row['views']],
                        'seconds',round(row['seconds'],3),flush=True)
                    if learner.step%32==0 or iteration==args.route5_steps-1:
                        val=validation(store,model,codec,root/('validation_%06d'%learner.step),config,split['validation'])
                        history.append(dict(step=learner.step,**val['statistics']))
                        if val['statistics']['greedy']['mean_objective']<=best:best=val['statistics']['greedy']['mean_objective'];best_path=path
                        print('VALIDATION',learner.step,val['statistics'],flush=True)
            save_json(root/'completed.json',dict(steps=learner.step,best_checkpoint=str(best_path),validation_history=history,Actual_calls=codec.actual_calls,
                BD_rate_measured=False,performance_qualified=False,extend_to512=False))
    except BaseException as error:
        save_json(root/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),step=learner.step));raise
    finally:
        if codec is not None:codec.close()


if __name__=='__main__':main()
