"""Four matched on-policy steps per proposal mode. No Oracle teachers in updates."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.training.route5_learning import ActualCDLearner,restore_checkpoint,save_checkpoint
from models.utils.training.route5_training import frame_observation,run_plan,validate
from models.utils.pointcloud.route5_actions import build_context_menu,amount_choices
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import save_json,sha256
from diagnose import trajectory_logp
from dataclasses import replace


def watch_oracle(frame,model,config):
    # Evaluation-only probability probe: never used by learner.update.
    trajectory=json.loads((ROOT/'experiments/route5_phase25/expanded_context32/trajectory_frame0.json').read_text())
    menu=build_context_menu(frame['observation'].hierarchy,frame['native_context'],frame['support'],config['max_ratio'],512,17)
    mode=config.get('amount_mode','fractional')
    if 32 not in amount_choices(menu.maximum_charge,mode):
        return dict(ordered_trajectory_log_probability=None,configured_budget_support=False,configured_trajectory_probability=0.,
            reason='Proven 32-edit trajectory is outside current configured Amount support')
    with torch.no_grad():
        encoded=model.encoder(frame['coordinates'],observation=frame['observation']);bl,fn=model.distribution(encoded,menu,mode);al=fn(32)
        lp=trajectory_logp(bl,al,menu,trajectory,mode)
        return dict(ordered_trajectory_log_probability=float(lp),
            configured_budget_support=True,amount_mode=mode,
            Keep_probability=float(bl.double().softmax(0)[0]),
            probability_scope='Fixed diagnostic ordered trajectory, not unordered-plan marginal; no teacher use')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--multiscale-only',action='store_true');args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'observations').mkdir()
    torch.set_num_threads(2);torch.manual_seed(42)
    known={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for path in parent.glob('*/frame.json'):
            d=json.loads(path.read_text());known[d['identity']]=str(path.parent)
    sources=[Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply'),Path('/data/maejima/data/ground/8i/loot/loot_vox10_1001.ply')]
    validation=Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply')
    checkpoint=ROOT/'experiments/route5_phase2/fast_smoke/step_000005.pth'
    codec=Route5ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    quality_args=SimpleNamespace(route5_pc_error=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'),route5_resolution=1023.)
    records=[]
    try:
        preparer=Route5VoxelEditor()
        frames=[frame_observation(source,preparer,codec,root/'observations',known)for source in sources]
        vf=frame_observation(validation,preparer,codec,root/'observations',known);del preparer
        for mode in (('context-stratified',)if args.multiscale_only else('uniform','context-stratified')):
            model=Route5VoxelEditor();learner=ActualCDLearner(model);gen=torch.Generator()
            saved=restore_checkpoint(checkpoint,model,learner,gen)
            config=dict(saved['config']);config['family_limit']=512
            config['inputs']=[str(x.resolve())for x in sources]
            config['input_sha256']=[sha256(x)for x in sources]
            if mode!='uniform':config['menu_mode']=mode
            if args.multiscale_only:config['amount_mode']='multiscale'
            steps=2 if args.multiscale_only else 4
            branch=root/mode;branch.mkdir()
            save_json(branch/'config.json',dict(config=config,comparison_initial_checkpoint=str(checkpoint),
                seed_protocol='same independent seed 7000+local_step; bounded %d additional steps'%steps,
                oracle_teachers_used=False))
            validate(vf,model,codec,branch/'validation_before',config,quality_args,learner.step)
            if mode!='uniform':save_json(branch/'oracle_probability_before.json',watch_oracle(frames[0],model,config))
            for i in range(steps):
                # Common random-number seeds across modes; all samples remain on-policy.
                gen.manual_seed(7000+i);f=frames[i%2];started=time.perf_counter()
                action,record,result=run_plan(f,model,codec,branch/('step_%02d'%i),config,gen,learner.step)
                old={name:p.detach().clone()for name,p in model.named_parameters()}
                record['learning']=learner.update(action['log_probability'],record['rate_percent'],record['CD'],f['identity'])
                dot=gn=un=0.
                for name,param in model.named_parameters():
                    delta=(param.detach()-old[name]).double();g=param.grad.detach().double()
                    dot-=float((delta*g).sum());gn+=float(g.square().sum());un+=float(delta.square().sum())
                record['update_descent_alignment']=dot/max((gn*un)**.5,1e-30)
                with torch.no_grad():
                    encoded=model.encoder(f['coordinates'],observation=f['observation'])
                    from models.utils.pointcloud.route5_actions import build_menu
                    seed=(config['seed']+record['step']*1009)%(2**32)
                    menu=build_context_menu(f['observation'].hierarchy,f['native_context'],f['support'],.002,512,seed)if mode!='uniform'else build_menu(f['observation'].hierarchy,.002,512,seed,f['support'])
                    amount_mode=config.get('amount_mode','fractional')
                    bl,fn=model.distribution(encoded,menu,amount_mode);al=fn(action['requested_budget'])
                    record['sampled_log_probability_after_update']=float(trajectory_logp(bl,al,menu,action,amount_mode))
                record.update(mode=mode,local_step=i,seconds=time.perf_counter()-started)
                save_json(branch/('step_%02d'%i)/'post_update.json',record);records.append(record)
                print(mode,i,'R',record['rate_percent'],'CD',record['CD'],
                    'Add/Prune',record['operations']['Add'],record['operations']['Prune'],flush=True)
                del encoded
            if mode!='uniform':save_json(branch/'oracle_probability_after.json',watch_oracle(frames[0],model,config))
            validate(vf,model,codec,branch/'validation_after',config,quality_args,learner.step)
            save_checkpoint(branch/('diagnostic_step_%06d.pth'%learner.step),model,learner,gen,config,known)
            torch.save(dict(schema='route5_phase2_inference_v1',model=model.state_dict(),config=config),branch/'inference.pth')
            del model,learner
        save_json(root/'completed.json',dict(Actual_calls=codec.actual_calls,optimizer_steps=len(records),records=records,
            performance_qualified=False,BD_rate_measured=False,long_training_started=False))
    finally:codec.close()


if __name__=='__main__':main()
