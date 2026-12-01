"""Bounded Phase2.6 feasibility study. Independent runner, no learning."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from stream_audit import canonical,coordinate_hash,breakdown
from plan_profiles import sample_profile
from experiments.route5_phase25.diagnose import context_delta,trajectory_logp,plan_statistics
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.route5_actions import build_context_menu,sample_legal_plan,amount_choices,execute_plan
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy,compare_hierarchies
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from models.utils.training.route5_training import frame_observation,validate
from models.utils.training.route5_learning import restore_checkpoint
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256


class LimitedCodec(Route5ActualCodec):
    def encode(self,source,folder,context=False,decode=True):
        if self.actual_calls+getattr(self,'prior_calls',0)>=40:raise RuntimeError('Phase2.6 Actual cap reached')
        return super().encode(source,folder,context,decode)


def order_controls(root,codec):
    root.mkdir();gt=canonical(read_vertices('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply')[0])
    mine=canonical(read_vertices(ROOT/'experiments/route5_phase25/multiscale_training/context-stratified/step_00/MINE.ply')[0])
    records=[];decoded_reference={}
    for order in ('canonical','reverse','shuffle_37'):
        for label,points in [('GT',gt),('MINE',mine)]:
            if order=='reverse':points=points[::-1]
            elif order=='shuffle_37':points=points[np.random.RandomState(37).permutation(len(points))]
            folder=root/(order+'_'+label);folder.mkdir();write_geometry(folder/'input.ply',points)
            actual=codec.encode(folder/'input.ply',folder/'codec',context=True,decode=True)
            decoded=canonical(read_vertices(actual['decoded_path'])[0])
            if order=='canonical':decoded_reference[label]=decoded
            prior=decoded_reference[label]
            changed=int((RowIndex(prior).find(decoded)<0).sum()+(RowIndex(decoded).find(prior)<0).sum())
            record=dict(order=order,label=label,input_set_sha256=coordinate_hash(points),actual=actual,
                stream=breakdown(actual),decoded_set_sha256=coordinate_hash(decoded),
                decoded_symmetric_difference_from_canonical=changed,decoded_points=len(decoded),
                input_order_sha256=hashlib.sha256(points.copy().tobytes()).hexdigest())
            save_json(folder/'measurement.json',record);records.append(record)
            print('order',order,label,actual['bits'],'decoded set difference',changed,flush=True)
    save_json(root/'completed.json',dict(records=records,new_encodes=6,new_decodes=6))
    return records


def evaluate(frame,menu,action,codec,folder,metadata):
    folder.mkdir();started=time.perf_counter()
    edited,op=execute_plan(frame['coordinates'],menu,action);points=canonical(edited.numpy())
    geometry=frame['reference'].measure(points,workers=2);write_geometry(folder/'MINE.ply',points)
    actual=codec.encode(folder/'MINE.ply',folder/'codec',context=True,decode=False)
    after=build_hierarchy(torch.from_numpy(points),4,neighbors=False)
    delta=compare_hierarchies(frame['observation'].hierarchy,after)
    changes=[dict(added=len(x['added']),removed=len(x['removed']),mask_changes=int(x['changed_child_mask'].sum()))for x in delta['levels']]
    if metadata.get('profile')=='SR_control'and(changes[2]['added']or changes[2]['removed']):raise ValueError('SR control changed X2')
    rate=100.*(actual['bits']/frame['actual']['bits']-1.)
    r=dict(metadata,source=frame['source'],GT_bits=frame['actual']['bits'],MINE_bits=actual['bits'],
        rate_percent=rate,CD=geometry['chamfer'],max_edit_distance=geometry['max_distance'],
        objective=3.*rate+150.*geometry['chamfer'],operations=op,
        before_counts=frame['observation'].hierarchy.counts.tolist(),after_counts=after.counts.tolist(),
        hierarchy_delta=changes,families=plan_statistics(menu,action),actual=actual,stream=breakdown(actual),
        context=context_delta(frame['actual']['native_context'],actual['native_context']),
        seconds=time.perf_counter()-started,input_canonical=True,within_provisional_CD_ceiling=geometry['chamfer']<=.001)
    save_json(folder/'measurement.json',r)
    save_json(folder/'trajectory.json',dict(selected=action['selected'],requested_budget=action['requested_budget'],menu_seed=17))
    print(metadata['case'],'R',rate,'CD',r['CD'],'A/P',op['Add'],op['Prune'],flush=True)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-ratio',type=float,default=.006,help='Common diagnostic cap; checkpoint was trained with .002')
    args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'observations').mkdir()
    torch.set_num_threads(2);torch.manual_seed(42)
    model=Route5VoxelEditor().eval();checkpoint=ROOT/'experiments/route5_phase25/multiscale_training/context-stratified/inference.pth'
    saved=restore_checkpoint(checkpoint,model);config=dict(saved['config']);config.update(max_ratio=args.max_ratio,family_limit=512)
    save_json(root/'config.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),config=config,
        budgets=[32,128,512,1024],profiles=['policy_conditional','favourable_mix','SR_control'],
        CD_ceiling=.001,new_loss_or_network=False,optimizer_steps=0,max_new_encodes=40))
    known={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for path in parent.glob('*/frame.json'):
            d=json.loads(path.read_text());known[d['identity']]=str(path.parent)
    sources=[Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply'),Path('/data/maejima/data/ground/8i/loot/loot_vox10_1001.ply')]
    codec=LimitedCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    records=[];ablation=[]
    try:
        order=order_controls(root/'ordering',codec)
        for fi,source in enumerate(sources):
            frame=frame_observation(source,model,codec,root/'observations',known)
            # Fresh canonical GT from the ordering control is a matching baseline.
            if fi==0:frame['actual']=next(r['actual']for r in order if r['order']=='canonical'and r['label']=='GT')
            menu=build_context_menu(frame['observation'].hierarchy,frame['native_context'],frame['support'],config['max_ratio'],512,17)
            with torch.no_grad():
                encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
                bl,fn=model.distribution(encoded,menu,'multiscale');choices=amount_choices(menu.maximum_charge,'multiscale')
                save_json(root/('frame%d_policy.json'%fi),dict(amount_choices=choices,budget_probabilities=bl.double().softmax(0).tolist(),
                    menu_candidates=len(menu.costs),max_charge=menu.maximum_charge,menu_seed=17,
                    candidate_band_histogram=np.histogram(menu.descriptors[torch.tensor(menu.levels)==2,14].numpy(),[0,.1,.5,.9,1.01])[0].tolist()))
                for budget in (32,128,512,1024):
                    logits=fn(budget)
                    for profile in ('policy_conditional','favourable_mix','SR_control'):
                        if profile=='policy_conditional':
                            fb=torch.full_like(bl,-torch.inf);fb[choices.index(budget)]=0
                            action=sample_legal_plan(fb,logits,menu,torch.Generator().manual_seed(917),amount_mode='multiscale')
                        else:action=sample_profile(menu,frame['support'],budget,profile,917)
                        if action['realized_charge']!=budget:raise ValueError('Budget could not be fully realized')
                        case='frame%d_K%d_%s'%(fi,budget,profile)
                        meta=dict(case=case,frame=fi,budget=budget,profile=profile,
                            diagnostic_oracle=profile!='policy_conditional',
                            policy_scope='Fixed-budget conditional Actor'if profile=='policy_conditional'else'GT-Native-stratum intervention, not learned inference',
                            configured_budget_probability=float(bl.double().softmax(0)[choices.index(budget)]),
                            ordered_policy_log_probability=float(trajectory_logp(bl,logits,menu,action,'multiscale')))
                        records.append(evaluate(frame,menu,action,codec,root/case,meta))
            # Conditional interaction checks only for a negative mixed Plan.
            promising=[r for r in records if r['frame']==fi and r['rate_percent']<0 and r['operations']['Add']and r['operations']['Prune']]
            if promising:
                winner=min(promising,key=lambda r:r['MINE_bits'])
                trajectory=json.loads((root/winner['case']/'trajectory.json').read_text());selected=trajectory['selected']
                for op in ('Add','Prune'):
                    keep=[i for i in selected if(bool(len(menu.removes[i]))==(op=='Prune'))]
                    charge=int(menu.costs[keep].sum());part=dict(selected=keep,requested_budget=charge,realized_charge=charge,
                        exhausted=False,menu_candidates=len(menu.costs))
                    meta=dict(case='frame%d_interaction_%s'%(fi,op),frame=fi,budget=charge,profile='interaction_'+op,
                        diagnostic_oracle=True,joint_reference=winner['case'])
                    ablation.append(evaluate(frame,menu,part,codec,root/meta['case'],meta))
            del frame,encoded
        # Network-only fixed Validation; no Oracle or selected Plan enters it.
        vf=frame_observation(Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply'),model,codec,root/'observations',known)
        validate(vf,model,codec,root/'fixed_validation',config,SimpleNamespace(route5_pc_error=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'),route5_resolution=1023.),0)
        save_json(root/'completed.json',dict(new_encodes=codec.actual_calls,records=records,ablation=ablation,
            ordering_cases=6,training_steps=0,performance_qualified=False,BD_rate_measured=False))
    finally:codec.close()


if __name__=='__main__':main()
