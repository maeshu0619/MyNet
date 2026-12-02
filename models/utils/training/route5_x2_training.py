"""明示指定のX2構造対応Route5。旧経路を変更しない訓練・検証runner。"""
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

from ...modules.route5_x2_policy import X2EditingPolicy
from .route5_x2_runtime import FrameStore,X2Learner,evaluate_plan,save_state,load_state
from ..loss.conditional_rd_metrics import measure
from utils.bdrate.io import save_json,sha256
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.route5_x2_actual import X2ActualCodec


def default_split():
    root=Path('/data/maejima/data/ground/8i')
    series=('longdress','loot','soldier','redandblack')
    def paths(numbers):return [str(root/s/('%s_vox10_%04d.ply'%(s,n)))for s,n in zip(series,numbers)]
    return dict(train=paths((1055,1004,539,1455))+paths((1056,1005,540,1456)),
                validation=paths((1081,1030,566,1480)),test=paths((1191,1140,676,1590)))


def fresh(config):
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    model=X2EditingPolicy();learner=X2Learner(model,config)
    return model,learner,torch.Generator().manual_seed(config['seed'])


def validation(store,model,codec,root,config,sources):
    root.mkdir();rows=[];model.eval()
    for i,source in enumerate(sources):
        frame=store.get(source);folder=root/('frame_%02d'%i)
        with torch.no_grad():
            encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
            _,record,actual=evaluate_plan(frame,model,encoded,codec,folder,torch.Generator().manual_seed(0),0,config,greedy=True,decode=True)
        qualities={}
        for label,a in [('GT',frame['actual']),('MINE',actual)]:
            d=folder/label;d.mkdir()
            request=dict(conditional_gt=source,output_dir=str(d),conditional_settings=dict(
                rd_pc_error=config['pc_error'],rd_cache=str(store.root/'normals'),resolution=1023.,rd_metric_threads=1))
            qualities[label]=measure(None,request,frame['reference'],a['decoded_path'])
        record['quality']=qualities;save_json(folder/'quality.json',record);rows.append(record)
    summary=dict(rows=rows,mean_rate=float(np.mean([r['rate_percent']for r in rows])),
        mean_CD=float(np.mean([r['CD']for r in rows])),mean_objective=float(np.mean([r['objective']for r in rows])),
        mean_d1_delta=float(np.mean([r['quality']['MINE']['sparsepcgc_decoded_d1_psnr']-r['quality']['GT']['sparsepcgc_decoded_d1_psnr']for r in rows])),
        mean_d2_delta=float(np.mean([r['quality']['MINE']['sparsepcgc_decoded_d2_psnr']-r['quality']['GT']['sparsepcgc_decoded_d2_psnr']for r in rows])))
    save_json(root/'summary.json',summary);model.train();return summary


def optimizer_step(model,learner,generator,frame,codec,folder,config,views):
    folder.mkdir();t=time.perf_counter()
    encoded=model.encoder(frame['coordinates'],observation=frame['observation']);actions=[];records=[]
    for view in range(views):
        seed=int(torch.randint(0,2**31-1,(1,),generator=generator))
        a,r,_=evaluate_plan(frame,model,encoded,codec,folder/('view_%d'%view),generator,seed,config,context=False)
        actions.append(a);records.append(r)
    metrics,raw=learner.update(actions,records,frame['identity'])
    row=dict(step=learner.step,views=records,learning=metrics,seconds=time.perf_counter()-t,
        CPU_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    save_json(folder/'update.json',row);return row,raw


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--test_route',type=int,required=True);p.add_argument('--route5-design',choices=['x2'],required=True)
    p.add_argument('--route5-mode',choices=['train','infer','validate'],required=True)
    p.add_argument('--route5-output',type=Path,required=True);p.add_argument('--route5-steps',type=int,default=128)
    p.add_argument('--route5-checkpoint',type=Path);p.add_argument('--route5-resume',type=Path)
    p.add_argument('--route5-input',nargs='+');p.add_argument('--route5-split',type=Path)
    p.add_argument('--route5-reuse-frames',nargs='*',type=Path,default=[])
    p.add_argument('--route5-pilot-steps',type=int,default=4);p.add_argument('--route5-views',type=int,choices=[1,2])
    p.add_argument('--route5-seed',type=int,default=42);p.add_argument('--route5-lr',type=float,default=3e-4)
    p.add_argument('--route5-max-ratio',type=float,default=.006)
    p.add_argument('--route5-codec-device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--route5-sparse-python',default='/home/maejima/miniconda3/envs/sparsepcgc/bin/python')
    args=p.parse_args(argv)
    if args.test_route!=5:p.error('Route5のみ')
    if args.route5_output.exists():p.error('既存出力の上書きは禁止')
    if args.route5_mode!='train'and not args.route5_checkpoint:p.error('推論にはcheckpointが必要')
    if args.route5_steps<1:p.error('Step数は正整数')
    torch.set_num_threads(2);split=json.loads(args.route5_split.read_text())if args.route5_split else default_split()
    sets=[set(split[k])for k in ('train','validation','test')]
    if any(sets[i]&sets[j]for i in range(3)for j in range(i)):p.error('データ分割が重複')
    for source in sum([split[k]for k in ('train','validation','test')],[]):
        if not Path(source).is_file():p.error('入力がない: '+source)
    root=args.route5_output.resolve();root.mkdir(parents=True)
    # 実行時の新経路コードを保存し、後日の編集と実験の再現条件を区別する。
    from utils.bdrate.route5_actual import ROOT
    code_paths=['models/modules/route5_x2_policy.py','models/utils/pointcloud/route5_x2_actions.py',
        'models/utils/training/route5_x2_runtime.py','models/utils/training/route5_x2_training.py','utils/bdrate/route5_x2_actual.py']
    for relative in code_paths:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,target)
    config=dict(seed=args.route5_seed,lr=args.route5_lr,max_ratio=args.route5_max_ratio,w_rate=3.,w_cd=150.,clip=1.,
        pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',condition=dict(voxel_size=1.,AE=0,SR=2),
        design='x2',device='cpu',codec_device=args.route5_codec_device)
    model,learner,generator=fresh(config)
    if args.route5_resume:
        saved=load_state(args.route5_resume,model,learner,generator)
        config['views']=saved['config']['views']
        for key in ('native_weights','candidate_version'):
            if key in saved['config']:config[key]=saved['config'][key]
        if config!=saved['config']or split!=saved['split']:raise ValueError('再開条件が不一致')
    elif args.route5_checkpoint:
        saved=load_state(args.route5_checkpoint,model);config=saved['config']
    save_json(root/'config.json',dict(config=config,split=split,arguments=vars(args),
        source_sha256={s:sha256(s)for s in sum([split[k]for k in ('train','validation','test')],[])},
        gate='128更新後、ValidationのRate<0かつD1/D2双方非悪化の場合のみ延長を検討。Testは設定選択に使用しない。'))
    codec=None
    try:
        codec=X2ActualCodec(root/'worker',args.route5_sparse_python,default_settings(args.route5_codec_device))
        if hasattr(codec,'process'):save_json(root/'worker_process.json',dict(worker_pid=codec.process.pid,parent_pid=os.getpid()))
        if 'native_weights'in config and config['native_weights']!=codec.fingerprint:
            raise ValueError('checkpointのNative重みが現在と異なる')
        store=FrameStore(root/'frames',model,codec,args.route5_reuse_frames)
        if args.route5_mode!='train':
            sources=args.route5_input or split['validation']
            result=validation(store,model,codec,root/'evaluation',config,sources)
            save_json(root/'completed.json',dict(validation=result,Actual_calls=codec.actual_calls));return
        method=saved['config']['views']if args.route5_resume else(args.route5_views or 1)
        if not args.route5_resume and not args.route5_views and args.route5_pilot_steps:
            pilots={};vectors={}
            for views in (1,2):
                m,l,g=fresh(config);rows=[];raws=[]
                for i in range(args.route5_pilot_steps):
                    f=store.get(split['train'][i%len(split['train'])])
                    row,raw=optimizer_step(m,l,g,f,codec,root/('pilot%d_%03d'%(views,i)),config,views)
                    rows.append(row);raws.append(raw)
                    print('PILOT',views,i+1,[x['rate_percent']for x in row['views']],flush=True)
                x=np.stack(raws);vectors[str(views)]=x
                pilots[str(views)]=dict(raw_gradient_trace_variance=float(np.var(x,axis=0,ddof=1).sum()),
                    negative_fraction=float(np.mean([v['rate_percent']<0 for r in rows for v in r['views']])),
                    mean_seconds=float(np.mean([r['seconds']for r in rows])))
                del m,l,g,rows,raws
            # 同じActual回数あたりの分散と負Rate発見率を両方確認する。
            if 2*pilots['2']['raw_gradient_trace_variance']<pilots['1']['raw_gradient_trace_variance']and pilots['2']['negative_fraction']>=pilots['1']['negative_fraction']:method=2
            np.savez_compressed(root/'pilot_gradients.npz',**vectors)
            save_json(root/'pilot.json',dict(results=pilots,chosen_views=method,small_sample_not_convergence_evidence=True))
            model,learner,generator=fresh(config)
        config['views']=method
        if args.route5_resume:method=config['views']
        initial=validation(store,model,codec,root/'validation_initial',config,split['validation'])
        best=initial['mean_objective'];best_path=root/('checkpoint_%06d.pth'%learner.step)
        # 重みfingerprintと候補生成仕様も自己完結したcheckpointへ記録する。
        config['native_weights']=codec.fingerprint
        config['candidate_version']='X2-face-witness/X4-small-bundle/SR-control-v1'
        save_state(best_path,model,learner,generator,config,split)
        history=[]
        with(root/'steps.jsonl').open('x')as journal:
            for iteration in range(args.route5_steps):
                frame=store.get(split['train'][learner.step%len(split['train'])])
                row,unused_gradient=optimizer_step(model,learner,generator,frame,codec,root/('step_%06d'%(learner.step+1)),config,method)
                journal.write(json.dumps(row)+'\n');journal.flush()
                print('STEP',learner.step,'Rate', [round(v['rate_percent'],6)for v in row['views']],
                    'CD',[round(v['CD'],8)for v in row['views']],'Add/Prune',[(v['operations']['Add'],v['operations']['Prune'])for v in row['views']],
                    'seconds',round(row['seconds'],3),flush=True)
                # 小さい状態を毎更新保存し、失敗時も完了済み更新を失わない。
                path=root/('checkpoint_%06d.pth'%learner.step);save_state(path,model,learner,generator,config,split)
                if learner.step%32==0 or iteration==args.route5_steps-1:
                    val=validation(store,model,codec,root/('validation_%06d'%learner.step),config,split['validation'])
                    history.append(dict(step=learner.step,**val))
                    if val['mean_objective']<=best:best=val['mean_objective'];best_path=path
                    print('VALIDATION',learner.step,val['mean_rate'],val['mean_d1_delta'],val['mean_d2_delta'],flush=True)
        save_json(root/'completed.json',dict(steps=learner.step,best_checkpoint=str(best_path),validation_history=history,
            Actual_calls=codec.actual_calls,compression_target_achieved=False,BD_rate_measured=False,
            extension_gate_met=bool(history and history[-1]['mean_rate']<0 and history[-1]['mean_d1_delta']>=0 and history[-1]['mean_d2_delta']>=0)))
    except BaseException as error:
        save_json(root/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),step=learner.step));raise
    finally:
        if codec is not None:codec.close()


if __name__=='__main__':main()
