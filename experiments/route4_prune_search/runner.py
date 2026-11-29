"""Frozen checkpoint/Prune position study; only independent artifacts are written."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.route4_frozen_rd.runner import Study,initial,CHECKPOINTS,VALIDATION,VOXELS,digest,rowhash
from experiments.route4_frozen_rd.common import grid
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import save_json,sha256

ARCHIVE=Path('/data/maejima/log/independent_experiments/20261129_route4_frozen_rd_d7dsungc/study_v2')
CHECKPOINT_LIST=['25','42','100','136','177']
SIZES=[1.5,2.,3.]
DENSE=sorted(VOXELS+[1.75,2.25,2.5])
TEST=[f'/data/maejima/data/ground/8i/{s}/{s}_vox10_{n:04d}.ply' for s,n in
      [('longdress',1348),('loot',1248),('redandblack',1748),('soldier',784)]]


class PruneStudy(Study):
    def __init__(self,folder,stage):
        super().__init__(folder,stage)
        self.override=None
        for p in (ARCHIVE/'measurements').glob('*/measurement.json'):
            r=json.loads(p.read_text());self.actual_cache[(r['gt'],r['grid_hash'],r['voxel_size'],tuple(r['phase']))]=r['codec']
    def normals(self,gt):
        p=ARCHIVE/'normals_consistent'/Path(gt).stem/'normals.ply'
        return p if p.exists() else super().normals(gt)
    def metric_gt(self,gt):
        p=ARCHIVE/'metric_references'/(Path(gt).stem+'.ply')
        return p if p.exists() else super().metric_gt(gt)
    def plan(self,*args,**kwargs):
        if self.override is not None:return self.override
        import utils.bdrate.runner as legacy
        original=legacy.run_command
        def capture(command,*a,**k):
            command=list(command)
            if Path(command[1]).name=='capture_worker.py':command[1]=str(Path(__file__).with_name('capture_worker.py'))
            return original(command,*a,**k)
        legacy.run_command=capture
        try:return super().plan(*args,**kwargs)
        finally:legacy.run_command=original
    def custom(self,gt,v,cp,candidates,label,details=None):
        plan=dict(candidates=candidates,inference_seconds=0.)
        self.override=plan
        try:return self.measure(gt,v,checkpoint=cp,families=('Prune',),label=label,case=details)
        finally:self.override=None


def cost(row,anchor):
    result={}
    for metric in ('d1','d2'):
        points=sorted(anchor,key=lambda r:r[metric+'_psnr'])
        q=np.array([r[metric+'_psnr']for r in points]);b=np.array([r['bits']for r in points])
        if np.any(np.diff(q)<=0) or np.any(np.diff(b)<=0):raise ValueError('Nonmonotonic GT RD curve; no envelope/extrapolation')
        quality=row[metric+'_psnr']
        if not q[0]<=quality<=q[-1]:return None
        delta=math.log10(row['bits'])-float(PchipInterpolator(q,np.log10(b))(quality))
        result[metric]=dict(log_rate_delta=delta,equal_quality_percent=100*(10**delta-1))
    return result


def aggregate(rows,anchors):
    costs=[cost(r,anchors[r['gt']])for r in rows]
    if any(c is None for c in costs):return dict(d1=float('inf'),d2=float('inf'),objective=float('inf'))
    means={m:float(np.mean([c[m]['log_rate_delta']for c in costs]))for m in ('d1','d2')}
    return dict(means,objective=.5*(means['d1']+means['d2'])+.5*max(means.values()))


def setup(folder):
    initial(folder)
    for name in ('normal_convention_v2.json','metric_release_control.json'):
        shutil.copyfile(ARCHIVE/name,folder/name)
    protect=json.loads((folder/'protected_before.json').read_text())
    for cp in CHECKPOINT_LIST:
        for path in (CHECKPOINTS/(cp+'.pth'),CHECKPOINTS/(cp+'.pth.actor_critic_runtime.pth')):
            if path.exists():protect[str(path)]=sha256(path)
    for path in Path(__file__).parent.parent.joinpath('route4_frozen_rd').glob('*.py'):protect[str(path)]=sha256(path)
    final=Path(json.loads((ARCHIVE/'final_results.json').read_text())['report_directory'])
    for path in final.iterdir():
        if path.is_file():protect[str(path)]=sha256(path)
    save_json(folder/'protected_extended.json',protect)
    save_json(folder/'start_state.json',dict(git_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=__import__('subprocess').check_output(['git','status','--short'],cwd=ROOT,text=True),existing_user_changes_preserved=True))
    training=json.loads(Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json').read_text())
    assert all(Path(p).is_file()for p in TEST)
    if any(Path(p).stem in json.dumps(training) for p in TEST):raise RuntimeError('Proposed test appears in training manifest')
    old_test=json.loads((ARCHIVE/'protocol.json').read_text())['test']
    assert not set(TEST)&set(old_test+VALIDATION)
    save_json(folder/'prune_protocol.json',dict(checkpoints=CHECKPOINT_LIST,screen_voxels=SIZES,validation=VALIDATION,test=TEST,
        dense_voxels=DENSE,AE=0,SR=2,voxel_origin=[0,0,0],normal_convention='Same Original-GT KNN16 plus sign-MST as previous frozen study',
        checkpoint_preselection='42 previous reference; 25 earlier candidate; 100 transition; 136/177 near low saved Validation objective episodes',
        selection='Validation only, mean D1/D2 matched-quality log-rate with worse-metric penalty',
        test_gate='Strict improvement in BOTH mean D1 and D2 log-rate by >0.0002 vs42 Prune100 on 3 sizes; then full Validation curves must improve BOTH BD metrics',
        target_reference=dict(d1=-2.135,d2=-2.498),reference_not_same_protocol=True,
        test_role='New held-out frames, same known sequences; not an untouched external sequence dataset',
        no_training=True,no_encoder_test_search=True,screen_rule_grid=['full','score_drop25','score_drop50','geometry_drop25','region_drop0','region_drop1','region_drop2','region_drop3','replace10','replace25']))


def screen(study):
    anchors={gt:[study.measure(gt,v,baseline=True,label='baseline9')for v in DENSE]for gt in VALIDATION}
    rows={}
    for cp in CHECKPOINT_LIST:
        rows[cp]=[study.measure(gt,v,checkpoint=cp,families=('Prune',),label='checkpoint_screen')for gt in VALIDATION for v in SIZES]
        save_json(study.folder/('screen_'+cp+'.json'),dict(checkpoint=cp,rows=rows[cp],score=aggregate(rows[cp],anchors)))
        print('CHECKPOINT_SCREEN',cp,aggregate(rows[cp],anchors),flush=True)
    save_json(study.folder/'checkpoint_screen.json',dict(anchors=anchors,checkpoints={cp:dict(rows=r,score=aggregate(r,anchors))for cp,r in rows.items()}))
    return anchors,rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--stage',choices=['screen','positions','test','report','all'],default='all');a=p.parse_args()
    if not a.resume:setup(a.output)
    study=PruneStudy(a.output,a.stage)
    try:
        if a.stage in ('screen','all'):screen(study)
        if a.stage in ('positions','all'):
            from experiments.route4_prune_search.positions import run
            run(study)
        if a.stage in ('test','all'):
            from experiments.route4_prune_search.evaluate import run
            run(study)
        if a.stage in ('report','all'):
            from experiments.route4_prune_search.report import run
            run(study)
        save_json(a.output/(a.stage+'_completed.json'),dict(completed=True))
    finally:study.close()


if __name__=='__main__':main()
