"""Read-only probability audit at diagnostic and saved-checkpoint caps; no Actual."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.training.route5_learning import restore_checkpoint
from models.utils.training.route5_training import frame_observation
from models.utils.pointcloud.route5_actions import build_context_menu,amount_choices
from experiments.route5_phase25.diagnose import trajectory_logp
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import sha256,save_json


class CachedOnly:
    settings=default_settings()
    fingerprint={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}
    def encode(self,*args,**kwargs):raise RuntimeError('No new Actual allowed in probability audit')


def main():
    here=Path(__file__).resolve().parent;out=here/'policy_audit';out.mkdir(exist_ok=False);(out/'observations').mkdir()
    torch.set_num_threads(2);model=Route5VoxelEditor().eval()
    saved=restore_checkpoint(ROOT/'experiments/route5_phase25/multiscale_training/context-stratified/inference.pth',model)
    known={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for path in parent.glob('*/frame.json'):
            d=json.loads(path.read_text());known[d['identity']]=str(path.parent)
    study=json.loads((here/'actual_study/completed.json').read_text());results=[]
    sources=[Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply'),Path('/data/maejima/data/ground/8i/loot/loot_vox10_1001.ply'),Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply')]
    with torch.no_grad():
        for fi,source in enumerate(sources):
            frame=frame_observation(source,model,CachedOnly(),out/'observations',known)
            encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
            original=None
            for cap in (.002,.006):
                menu=build_context_menu(frame['observation'].hierarchy,frame['native_context'],frame['support'],cap,512,17)
                if original is None:original=menu
                else:
                    for field in ('anchors','targets','costs','levels'):np.testing.assert_array_equal(getattr(menu,field),getattr(original,field))
                    torch.testing.assert_close(menu.descriptors,original.descriptors,atol=0,rtol=0)
                bl,fn=model.distribution(encoded,menu,'multiscale');choices=amount_choices(menu.maximum_charge,'multiscale');rows=[]
                for r in study['records']:
                    if r['frame']!=fi:continue
                    action=json.loads((here/'actual_study'/r['case']/'trajectory.json').read_text())
                    rows.append(dict(case=r['case'],budget=r['budget'],budget_probability=float(bl.double().softmax(0)[choices.index(r['budget'])]),
                        ordered_log_probability=float(trajectory_logp(bl,fn(r['budget']),menu,action,'multiscale'))))
                # Proper free-budget inference uses menu seed0, not diagnostic seed17.
                inference_menu=build_context_menu(frame['observation'].hierarchy,frame['native_context'],frame['support'],cap,512,0)
                action,_=model.act(frame['coordinates'],inference_menu,torch.Generator(),observation=frame['observation'],greedy=True,amount_mode='multiscale')
                results.append(dict(frame=fi,source=str(source),cap=cap,saved_checkpoint_cap=saved['config']['max_ratio'],
                    Keep_probability=float(bl.double().softmax(0)[0]),
                    free_inference_budget=action['requested_budget'],free_inference_realized_charge=action['realized_charge'],
                    exact_same_atomic_menu_across_caps=True,case_probabilities=rows,
                    probability_scope='Conditional on fixed GT and sampled menu. Ordered trajectories, not all improving plans.'))
            del frame,encoded,original
    save_json(out/'completed.json',dict(records=results,new_encodes=0,training_steps=0))


if __name__=='__main__':main()
