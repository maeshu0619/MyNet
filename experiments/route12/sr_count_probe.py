"""Actual check of exact SR reuse when only final N0 changes.

This is a dependency diagnostic, not a learned proposal/selection replacement.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from .data import Corpus
from experiments.route10.unified_replay import grid
from experiments.route9_count_joint.collect import signature
from experiments.route9.array_ops import unique_rows
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_best.count_trial import adjust_count
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256


CODE='''import sys,numpy as np,torch
z=np.load(sys.argv[1]);n=int(sys.argv[2]);target=sys.argv[3]
ids=torch.from_numpy(z['row_indices'].copy()).long()
score=torch.from_numpy(z['logits'].copy()).reshape(-1)
chosen=ids[torch.topk(score[ids],min(len(ids),n)).indices].numpy()
np.save(target,z['coordinates'][chosen,1:])
'''


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    a=p.parse_args(argv);r=a.run_root.resolve();r.mkdir(parents=True,exist_ok=False)
    corpus=Corpus(r,3)
    try:
        state=corpus.state('loot',3.,247);x=grid(state.anchor,state.record)
        parent,inverse,count=unique_rows(x//2,return_inverse=True,return_counts=True)
        safe=np.flatnonzero((count[inverse]>1)&np.all(x>x.min(0),1)&np.all(x<x.max(0),1))
        before=signature(state.anchor);results=[]
        original_n0=state.anchor['n0']
        options=[('same',None,x),('prune_A',int(safe[0]),np.delete(x,safe[0],axis=0)),
                 ('prune_B',int(safe[-1]),np.delete(x,safe[-1],axis=0)),('add',None,adjust_count(x,1))]
        for label,index,points in options:
            if points is None:raise ValueError('The one-point Count control is illegal')
            env=corpus.envs.get(state.record);env.frame.base,env.ready,env.v=state.gt,True,3.
            row=state.anchor if label=='same' else env.encode(points)
            after=signature(row)
            for key in ('main','ordered_x2','origin','width'):
                if before[key]!=after[key]:raise ValueError('SR reuse precondition changed: '+key)
            if before['counts'][1]!=after['counts'][1] or state.anchor['native_contract']!=row['native_contract']:
                raise ValueError('SR reuse N1/Native contract changed')
            output=r/(label+'.npy');tick=time.perf_counter()
            subprocess.run(['/home/maejima/miniconda3/envs/sparsepcgc/bin/python','-B','-c',CODE,
                            state.anchor['actual']['logits'],str(len(points)),str(output)],check=True)
            predicted=unique_rows((np.load(output)+np.asarray(before['origin']))*3.)
            equal=np.array_equal(predicted,decoded(row))
            if not equal:raise RuntimeError('Cached final SR scores do not reproduce Actual')
            results.append(dict(label=label,removed_input=x[index].tolist() if index is not None else None,
                                n0=len(points),n1=row['n1'],bits=row['bits'],
                                predicted_decoded_equal=True,row=row,seconds_with_process_start=time.perf_counter()-tick))
        same_prediction=np.array_equal(decoded(results[1]['row']),decoded(results[2]['row']))
        if not same_prediction:raise RuntimeError('Native-equivalent one-point removals decoded differently')
        removed=decoded(state.anchor)
        from models.utils.pointcloud.autonomous_context_arrays import RowIndex
        lost=removed[RowIndex(decoded(results[1]['row'])).find(removed)<0]
        distances={v['label']:float(np.linalg.norm(lost/3.-np.asarray(v['removed_input']),axis=1).min())
                   for v in results if v['removed_input'] is not None and len(lost)}
        atomic_json(r/'summary.json',dict(results=results,prune_locations_same_decode=same_prediction,
                    removed_sr_points=lost.tolist(),input_prune_to_sr_change_distance_voxels=distances,
                    immutable_logits_sha256=sha256(state.anchor['actual']['logits']),
                    rule='Only N0 may differ; same ordered X2, N1, Native weights/backend, origin, width required',
                    production_integrated=False))
        print('Exact cached-SR cases',len(results),'distances',distances,flush=True)
    finally:corpus.close()


if __name__=='__main__':main()
