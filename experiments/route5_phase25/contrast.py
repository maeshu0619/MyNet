"""Finite same-menu Native-context coverage contrasts; diagnostic Oracle only."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from diagnose import evaluate,trajectory_logp,family_ids
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.route5_actions import build_menu,sample_legal_plan
from models.utils.pointcloud.hierarchical_occupancy import load_native_context
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from models.utils.training.route5_training import frame_observation
from models.utils.training.route5_learning import restore_checkpoint
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--context-stratified',action='store_true');p.add_argument('--budget',type=int,default=64)
    p.add_argument('--extremes',action='store_true');args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'observations').mkdir()
    torch.set_num_threads(2);torch.manual_seed(42);model=Route5VoxelEditor().eval()
    restore_checkpoint(ROOT/'experiments/route5_phase2/fast_smoke/inference.pth',model)
    known={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for f in parent.glob('*/frame.json'):
            d=json.loads(f.read_text());known[d['identity']]=str(f.parent)
    sources=[Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply'),Path('/data/maejima/data/ground/8i/loot/loot_vox10_1001.ply')]
    codec=Route5ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    records=[]
    try:
        for fi,source in enumerate(sources):
            frame=frame_observation(source,model,codec,root/'observations',known)
            context=load_native_context(frame['actual']['native_context'],frame['coordinates'])
            if args.context_stratified:
                from context_menu import build_context_menu
                menu=build_context_menu(frame['observation'].hierarchy,context,frame['support'],limit=512,seed=17)
            else:menu=build_menu(frame['observation'].hierarchy,.006,512,17,frame['support'])
            menu=replace(menu,maximum_charge=args.budget);ids=family_ids(menu)
            coords,prob,label=context.observations[2]
            lookup=RowIndex(coords[:,1:].numpy());parent=menu.targets//4;idx=lookup.find(parent)
            values=np.full(len(idx),np.nan);values[idx>=0]=prob.numpy()[idx[idx>=0]]
            with torch.no_grad():
                encoded=model.encoder(frame['coordinates'],observation=frame['observation']);bl,al_fn=model.distribution(encoded,menu);al=al_fn(args.budget)
                occupancy_contrast=(ids==2)&(values<(.1 if args.extremes else .5))
                coverage=dict(frame=str(source),context_stratified=args.context_stratified,
                    prune_X2_Native_probability_histogram=np.histogram(values[ids==2],[0,.1,.5,.9,1.01])[0].tolist(),
                    low_probability_prune_events=int(occupancy_contrast.sum()),
                    low_probability_prune_voxel_charge=int(menu.costs[occupancy_contrast].sum()),
                    initial_probability_mass=float(torch.softmax(al.double(),0)[torch.tensor(occupancy_contrast)].sum()),
                    warning='Before-edit p is proposal coverage only. Not an Actual gain label.')
                fb=torch.full_like(bl,-torch.inf);fb[-1]=0
                samples=[]
                for trial in range(128):
                    sample=sample_legal_plan(fb,al,menu,torch.Generator().manual_seed(10000+trial))
                    chosen=np.array(sample['selected'],dtype=np.int64)
                    samples.append(dict(low_p_charge=int(menu.costs[chosen[occupancy_contrast[chosen]]].sum()),
                        total_charge=sample['realized_charge'],
                        all_low_p=bool(len(chosen)and occupancy_contrast[chosen].all())))
                coverage['conditional_policy_samples']=samples
                coverage['MC_scope']='128 budget-conditional policy samples without Actual; all_low_p is NOT a performance label'
                save_json(root/('frame%d_coverage.json'%fi),coverage)
                forced_budget=torch.full_like(bl,-torch.inf);forced_budget[-1]=0
                restricted=replace(menu,costs=np.where(occupancy_contrast,menu.costs,args.budget+1))
                fl=torch.where(torch.tensor(occupancy_contrast),torch.zeros_like(al),torch.full_like(al,-torch.inf))
                for attempt in range(64):
                    action=sample_legal_plan(forced_budget,fl,restricted,torch.Generator().manual_seed(17+attempt))
                    if not action['exhausted']:break
                if action['exhausted']:raise RuntimeError('Insufficient equal-budget low-p support')
                meta=dict(name='frame%d_low_p_X2'%fi,family='low_p_X2',menu_seed=17,
                    full_policy_log_probability=float(trajectory_logp(bl,al,menu,action)),
                    generating_distribution='uniform among predeclared Native low-p occupied X2; diagnostic Oracle, not on-policy training')
                records.append(evaluate(frame,menu,action,codec,root/meta['name'],meta))
                save_json(root/('trajectory_frame%d.json'%fi),dict(selected=action['selected'],requested_budget=args.budget,
                    menu_seed=17,context_stratified=args.context_stratified,source=str(source)))
                control_mask=((ids==3)&(menu.descriptors[:,7].numpy()>0)&(values>.5))if args.extremes else(ids==2)
                save_json(root/('frame%d_secondary_coverage.json'%fi),dict(candidate_events=int(control_mask.sum()),
                    unique_anchors=len(np.unique(menu.anchors[control_mask])),budget=args.budget))
                control=replace(menu,costs=np.where(control_mask,menu.costs,args.budget+1))
                fl=torch.where(torch.tensor(control_mask),torch.zeros_like(al),torch.full_like(al,-torch.inf))
                for attempt in range(64):
                    ca=sample_legal_plan(forced_budget,fl,control,torch.Generator().manual_seed(17+attempt))
                    if not ca['exhausted']:break
                if ca['exhausted']:raise RuntimeError('Control cannot match voxel budget')
                meta=dict(name='frame%d_%s'%(fi,'high_p_X2_add'if args.extremes else'uniform_X2_control'),
                    family='high_p_X2_add'if args.extremes else'uniform_X2_control',menu_seed=17,
                    full_policy_log_probability=float(trajectory_logp(bl,al,menu,ca)),
                    generating_distribution='Native-stratum diagnostic with matched voxel budget; NOT learned inference')
                records.append(evaluate(frame,menu,ca,codec,root/meta['name'],meta))
            del frame,context,encoded
        save_json(root/'completed.json',dict(Actual_calls=codec.actual_calls,records=records,performance_qualified=False))
    finally:codec.close()


if __name__=='__main__':main()
