"""Explicit Route5 train/infer/validate; single-condition physical Actual + CD."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from ...modules.route5_policy import Route5VoxelEditor
from ..pointcloud.hierarchical_occupancy import build_hierarchy,compare_hierarchies,load_native_context
from ..pointcloud.route5_actions import build_menu,build_context_menu,prepare_support,execute_plan
from ..loss.exact_geometry_reference import ExactGeometryReference
from ..loss.conditional_rd_metrics import measure as decoded_quality
from .route5_learning import ActualCDLearner,save_checkpoint,restore_checkpoint
from ..config.training_route import parse_training_route
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings


def frame_observation(path,model,codec,root,known):
    path=Path(path).resolve();key=sha256(path)
    identity=hashlib.sha256(json.dumps(dict(source=key,codec=codec.fingerprint,device=codec.settings['codec_device']),sort_keys=True).encode()).hexdigest()
    if identity in known:
        folder=Path(known[identity]);meta=json.loads((folder/'frame.json').read_text())
        if meta['identity']!=identity:raise ValueError('Observation identity mismatch')
        result=meta['actual']
        for stream,h in meta['stream_sha256'].items():
            if sha256(stream)!=h:raise ValueError('Cached bitstream changed')
        points=read_vertices(meta['grid'])[0]
    else:
        raw=read_vertices(path)[0]
        if not np.array_equal(raw,np.rint(raw))or (raw<0).any():
            raise ValueError('Phase2 requires nonnegative unit integer X0; no silent quantization/origin change')
        points=np.unique(raw.astype(np.int64),axis=0);folder=root/identity;folder.mkdir()
        grid=folder/'GT_grid.ply';write_geometry(grid,points)
        result=codec.encode(grid,folder/'codec',context=True)
        meta=dict(identity=identity,source=str(path),source_sha256=key,grid=str(grid),actual=result,
                  stream_sha256={s:sha256(s)for s in result['streams']})
        save_json(folder/'frame.json',meta);known[identity]=str(folder)
    coords=torch.from_numpy(points.astype(np.int64))
    context=load_native_context(result['native_context'],coords)
    observation=model.encoder.prepare_observation(coords,context)
    return dict(identity=identity,source=str(path),coordinates=observation.hierarchy.levels[0].coordinates,
        observation=observation,actual=result,grid=meta['grid'],reference=ExactGeometryReference(read_vertices(path)[0]),
        support=prepare_support(observation.hierarchy),native_context=context)


def run_plan(frame,model,codec,folder,config,generator,step,greedy=False):
    folder.mkdir();start=time.perf_counter();device=next(model.parameters()).device
    seed=0 if greedy else (int(config['seed'])+step*1009)%(2**32)
    if config.get('menu_mode','uniform')=='context-stratified':
        menu=build_context_menu(frame['observation'].hierarchy,frame['native_context'],frame['support'],
            config['max_ratio'],config['family_limit'],seed)
    else:
        menu=build_menu(frame['observation'].hierarchy,config['max_ratio'],config['family_limit'],seed,frame['support'])
    if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    action,encoded=model.act(frame['coordinates'],menu,generator,observation=frame['observation'],greedy=greedy,
                             amount_mode=config.get('amount_mode','fractional'))
    if device.type=='cuda':torch.cuda.synchronize()
    policy_seconds=time.perf_counter()-t
    edited,operations=execute_plan(frame['coordinates'],menu,action)
    mine=folder/'MINE.ply';write_geometry(mine,edited.numpy())
    # Whole-plan topology only; no duplicate neighbor/learned-feature calculation.
    after=build_hierarchy(edited.to(device),4,neighbors=False)
    delta=compare_hierarchies(encoded.hierarchy,after)
    changes=[dict(added=len(x['added']),removed=len(x['removed']),mask_changes=int(x['changed_child_mask'].sum()))for x in delta['levels']]
    geometry=frame['reference'].measure(edited.numpy(),workers=2)
    t=time.perf_counter()
    result=frame['actual']if operations['realized_charge']==0 else codec.encode(mine,folder/'codec',context=False,decode=greedy)
    actual_seconds=time.perf_counter()-t
    rate=100.*(result['bits']/frame['actual']['bits']-1.)
    record=dict(step=step,frame=frame['source'],GT_points=len(frame['reference'].points),
        input_voxels=len(frame['coordinates']),output_voxels=len(edited),GT_bits=frame['actual']['bits'],MINE_bits=result['bits'],
        rate_percent=rate,CD=geometry['chamfer'],max_edit_distance=geometry['max_distance'],operations=operations,
        budget_probabilities=action['budget_probabilities'],amount_choices=action['amount_choices'],
        support_exhausted=action['exhausted'],log_probability=float(action['log_probability'].detach()),
        hierarchy_delta=changes,before_counts=encoded.hierarchy.counts.tolist(),after_counts=after.counts.tolist(),
        policy_seconds=policy_seconds,actual_seconds=actual_seconds,forward_and_encode_seconds=time.perf_counter()-start,
        CUDA_peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda'else None,
        MINE_actual_encodes=int(operations['realized_charge']>0),noop_stream_reused=operations['realized_charge']==0)
    return action,record,result


def validate(frame,model,codec,folder,config,args,step):
    model.eval()
    with torch.no_grad():action,record,result=run_plan(frame,model,codec,folder,config,torch.Generator().manual_seed(0),step,True)
    # Explicit GT-estimated normals if no official normals supplied. Same GT
    # cache, peak and tool for baseline and MINE; NOT a training loss.
    settings=dict(rd_pc_error=str(args.route5_pc_error),rd_cache=str(folder/'normals'),resolution=args.route5_resolution,rd_metric_threads=1)
    qualities={}
    for label,actual in [('baseline',frame['actual']),('MINE',result)]:
        target=folder/label;target.mkdir()
        request=dict(conditional_settings=settings,conditional_gt=frame['source'],output_dir=str(target))
        qualities[label]=decoded_quality(None,request,frame['reference'],actual['decoded_path'])
    record['decoded_quality']=qualities
    record['normal_convention']='Original GT Open3D KNN16, shared; estimated, not CTC normals'
    save_json(folder/'validation.json',record);model.train();return record


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--test_route',type=parse_training_route,required=True)
    p.add_argument('--route5-mode',choices=['train','infer','validate'],required=True)
    p.add_argument('--route5-input',type=Path,nargs='+',required=True)
    p.add_argument('--route5-output',type=Path,required=True,help='New run directory, never overwrites')
    p.add_argument('--route5-steps',type=int,default=0,help='Additional training steps; explicitly required for train')
    p.add_argument('--route5-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--route5-codec-device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--route5-sparse-python',default='/home/maejima/miniconda3/envs/sparsepcgc/bin/python')
    p.add_argument('--route5-checkpoint',type=Path);p.add_argument('--route5-resume',type=Path)
    p.add_argument('--route5-validation',type=Path)
    p.add_argument('--route5-resolution',type=float,default=1023.)
    p.add_argument('--route5-pc-error',type=Path,default=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'))
    p.add_argument('--route5-max-ratio',type=float,default=.006)
    p.add_argument('--route5-family-limit',type=int,default=512)
    p.add_argument('--route5-menu-mode',choices=['uniform','context-stratified'],default='uniform',
                   help='Opt-in Phase2.5 Native context coverage; original Phase2 remains uniform')
    p.add_argument('--route5-amount-mode',choices=['fractional','multiscale'],default='fractional',
                   help='Opt-in integer fine-to-coarse budgets including Keep; no additional head')
    p.add_argument('--route5-lr',type=float,default=1e-4)
    p.add_argument('--route5-rate-weight',type=float,default=3.)
    p.add_argument('--route5-cd-weight',type=float,default=150.)
    p.add_argument('--route5-clip',type=float,default=1.)
    p.add_argument('--route5-seed',type=int,default=42)
    args=p.parse_args(argv)
    if args.test_route!=5:p.error('Explicit Route5 required')
    if args.route5_mode=='train'and args.route5_steps<1:p.error('Train requires explicit positive --route5-steps')
    if args.route5_mode!='train'and not args.route5_checkpoint:p.error('Inference/validation requires a Route5 Phase2 checkpoint')
    if args.route5_resume and args.route5_checkpoint:p.error('Use resume OR inference checkpoint')
    if args.route5_output.exists():p.error('Output exists; choose a new run directory')
    for f in args.route5_input+([args.route5_validation]if args.route5_validation else[]):
        if not f.is_file():p.error('Input not found: '+str(f))
    torch.set_num_threads(2);torch.manual_seed(args.route5_seed);np.random.seed(args.route5_seed);random.seed(args.route5_seed)
    config=dict(seed=args.route5_seed,max_ratio=args.route5_max_ratio,family_limit=args.route5_family_limit,
        lr=args.route5_lr,w_rate=args.route5_rate_weight,w_cd=args.route5_cd_weight,clip=args.route5_clip,
        device=args.route5_device,inputs=[str(x.resolve())for x in args.route5_input],
        input_sha256=[sha256(x)for x in args.route5_input],condition=dict(voxel=1.,AE=0,SR=2))
    settings=default_settings(args.route5_codec_device)
    config['codec_sha256']={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}
    config['codec_device']=args.route5_codec_device
    if args.route5_menu_mode!='uniform':config['menu_mode']=args.route5_menu_mode
    if args.route5_amount_mode!='fractional':config['amount_mode']=args.route5_amount_mode
    model=Route5VoxelEditor().to(args.route5_device)
    learner=ActualCDLearner(model,config['lr'],config['w_rate'],config['w_cd'],config['clip'])
    generator=torch.Generator().manual_seed(config['seed']);known={};saved=None
    if args.route5_resume:
        saved=restore_checkpoint(args.route5_resume,model,learner,generator)
        if saved['config']!=config:raise ValueError('Resume config/data/order differs from checkpoint')
        known=dict(saved['observation_cache'])
    elif args.route5_checkpoint:
        saved=restore_checkpoint(args.route5_checkpoint,model)
        if saved['config']['codec_sha256']!=config['codec_sha256']:raise ValueError('Inference codec weights changed')
        for k in ('max_ratio','family_limit'):config[k]=saved['config'][k]
        if 'menu_mode'in saved['config']:config['menu_mode']=saved['config']['menu_mode']
        if 'amount_mode'in saved['config']:config['amount_mode']=saved['config']['amount_mode']
    root=args.route5_output.resolve();root.mkdir(parents=True);(root/'observations').mkdir()
    save_json(root/'config.json',dict(config=config,arguments=vars(args),trainable_parameters=sum(x.numel()for x in model.parameters())))
    codec=None;frames=OrderedDict();records=[]
    try:
        codec=Route5ActualCodec(root/'worker',args.route5_sparse_python,settings)
        if saved and saved.get('codec_sha256',codec.fingerprint)!=codec.fingerprint:raise ValueError('Checkpoint codec weights changed')
        def frame(path):
            key=str(path.resolve())
            if key not in frames:frames[key]=frame_observation(path,model,codec,root/'observations',known)
            frames.move_to_end(key)
            while len(frames)>2:frames.popitem(last=False)
            return frames[key]
        if args.route5_validation:
            validate(frame(args.route5_validation),model,codec,root/'validation_before',config,args,learner.step)
        if args.route5_mode=='train':
            model.train()
            with(root/'steps.jsonl').open('x')as journal:
                for _ in range(args.route5_steps):
                    step=learner.step;source=args.route5_input[step%len(args.route5_input)]
                    started=time.perf_counter();f=frame(source)
                    action,record,result=run_plan(f,model,codec,root/('step_%06d'%step),config,generator,step)
                    t=time.perf_counter();record['learning']=learner.update(action['log_probability'],record['rate_percent'],record['CD'],f['identity'])
                    record['backward_update_seconds']=time.perf_counter()-t
                    checkpoint=root/('step_%06d.pth'%learner.step)
                    save_checkpoint(checkpoint,model,learner,generator,config,known)
                    record['step_seconds']=time.perf_counter()-started
                    save_json(root/('step_%06d'%step)/'measurement.json',record)
                    journal.write(json.dumps(record)+'\n');journal.flush();records.append(record)
                    print('Route5 step',learner.step,'Rate[%]',record['rate_percent'],'CD',record['CD'],
                          'Add/Prune',record['operations']['Add'],record['operations']['Prune'],'seconds',record['step_seconds'],flush=True)
            torch.save(dict(schema='route5_phase2_inference_v1',model=model.state_dict(),config=config),root/'inference.pth')
        else:
            model.eval()
            for i,source in enumerate(args.route5_input):
                f=frame(source)
                if args.route5_mode=='validate':record=validate(f,model,codec,root/('evaluate_%04d'%i),config,args,i)
                else:
                    with torch.no_grad():_,record,_=run_plan(f,model,codec,root/('infer_%04d'%i),config,generator,i,True)
                records.append(record);save_json(root/('result_%04d.json'%i),record)
        if args.route5_validation:
            validate(frame(args.route5_validation),model,codec,root/'validation_after',config,args,learner.step)
        save_json(root/'completed.json',dict(steps=learner.step,records=len(records),Actual_calls=codec.actual_calls,
            encoder_parameters=sum(x.numel()for x in model.encoder.parameters()),policy_parameters=sum(x.numel()for x in model.policy.parameters()),
            performance_qualified=False,BD_rate_measured=False,compression_target_percent=-10.,BD_rate_target_percent=-5.))
    except BaseException as error:
        save_json(root/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),completed_steps=learner.step));raise
    finally:
        if codec is not None:codec.close()
