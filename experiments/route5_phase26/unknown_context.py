"""Two bounded probes of legal Add positions omitted by Native-X2 coverage.

The production proposal, Policy and losses are unchanged. This is an explicit
diagnostic restoration of an unobserved-context stratum, not learned inference.
"""
import argparse
from pathlib import Path
import sys
import json

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from study import LimitedCodec,evaluate
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.route5_actions import build_menu
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from models.utils.training.route5_training import frame_observation
from models.utils.training.route5_learning import restore_checkpoint
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'observations').mkdir()
    torch.set_num_threads(2);torch.manual_seed(42);model=Route5VoxelEditor().eval()
    restore_checkpoint(ROOT/'experiments/route5_phase25/multiscale_training/context-stratified/inference.pth',model)
    known={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for path in parent.glob('*/frame.json'):
            d=json.loads(path.read_text());known[d['identity']]=str(path.parent)
    sources=[Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply'),Path('/data/maejima/data/ground/8i/loot/loot_vox10_1001.ply')]
    codec=LimitedCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings());records=[]
    # Study already used34. Share the phase-level safety ceiling.
    codec.prior_calls=34
    try:
        for fi,source in enumerate(sources):
            frame=frame_observation(source,model,codec,root/'observations',known)
            menu=build_menu(frame['observation'].hierarchy,.006,4096,17,frame['support'])
            context=frame['native_context'];c=context.observations[2][0][:,1:].numpy();lookup=RowIndex(c)
            add=np.array([not len(r)for r in menu.removes]);unobserved=add & (lookup.find(menu.targets//4)<0)
            p3=RowIndex(frame['observation'].hierarchy.levels[3].coordinates[:,1:].numpy())
            unknown_creates_X3=(p3.find(menu.targets[unobserved]//8)<0)
            save_json(root/('frame%d_coverage.json'%fi),dict(raw_uniform_family_limit=4096,unknown_Add_events=int(unobserved.sum()),
                unknown_Add_unique_anchors=len(np.unique(menu.anchors[unobserved])),
                unknown_Add_creates_new_X3_events=int(unknown_creates_X3.sum()),
                current_context_stratified_excludes_unobserved=True,normal_Policy_support=False))
            rng=np.random.RandomState(917);available=unobserved.copy();selected=[]
            for _ in range(32):
                legal=np.flatnonzero(available)
                if not len(legal):raise ValueError('Not enough unknown-context Add support')
                chosen=int(rng.choice(legal));selected.append(chosen)
                available[menu.add_incidence[int(menu.anchors[chosen])]]=False
            action=dict(selected=selected,requested_budget=32,realized_charge=32,exhausted=False,menu_candidates=len(menu.costs))
            meta=dict(case='frame%d_unknown_Add32'%fi,frame=fi,budget=32,profile='restored_unknown_Add',
                diagnostic_oracle=True,configured_Policy_probability=0.,reason='Actions absent from current context-stratified menu')
            records.append(evaluate(frame,menu,action,codec,root/meta['case'],meta));del frame
        save_json(root/'completed.json',dict(new_encodes=codec.actual_calls,records=records,training_steps=0,performance_qualified=False))
    finally:codec.close()


if __name__=='__main__':main()
