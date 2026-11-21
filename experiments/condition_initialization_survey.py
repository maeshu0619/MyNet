"""Training-only Actual survey of simultaneous Add/Prune/Adjust initial policies.

This is a finite heuristic study, not learned inference or a performance bound.
Uses the production legal pool, complete physical streams and final decoding.
No checkpoint, existing log, codec source or running process is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OPS = ('Add', 'Prune', 'Adjust')


def profiles():
    result = []
    for where in ('native', 'geometry', 'random', 'inverse'):
        for ratio in (.0005, .002, .005):
            result.append(dict(name=where+'_'+str(ratio), where=where,
                               ratios=[ratio]*3))
    for ratios in ((.001, .003, .001), (.002, .004, .002), (0., .002, .002),
                   (.002, 0., .002)):
        result.append(dict(name='native_'+'_'.join(map(str, ratios)),
                           where='native', ratios=list(ratios)))
    return result


def make_plan(points, pools, profile):
    """Joint legality state; no codec calls or independent per-op selection."""
    from models.utils.pointcloud.packed_voxel_set import PackedVoxelSet
    occupied = PackedVoxelSet(points)
    touched = set()
    low, high = points.min(0), points.max(0)
    anchors = {tuple(points[i]) for i in np.r_[points.argmin(0), points.argmax(0)]}
    counts = dict.fromkeys(OPS, 0)
    requested = {op: int(len(points)*ratio) for op, ratio in zip(OPS, profile['ratios'])}
    for i, op in enumerate(OPS):
        pool = pools[op]
        gains = np.asarray([c['optimistic_gain_bits'] for c in pool])
        geometry = np.asarray([c.get('geometry_cost', 1.) for c in pool])
        score = (gains if profile['where']=='native' else gains-3.*geometry
                 if profile['where']=='geometry' else -gains
                 if profile['where']=='inverse' else np.random.RandomState(21+i).normal(size=len(pool)))
        for j in np.argsort(-score, kind='stable'):
            if counts[op] >= requested[op]: break
            c = pool[j]
            old = {tuple(p) for p in c['remove_coords']}
            new = {tuple(p) for p in c['add_coords']}
            changed = old ^ new
            if not changed or changed & touched or old & anchors: continue
            if not old <= occupied or any(p in occupied and p not in old for p in new): continue
            if any((np.asarray(p)<low).any() or (np.asarray(p)>high).any() for p in new): continue
            if op=='Adjust' and max(abs(a-b) for a,b in zip(next(iter(old)),next(iter(new))))>1:
                raise ValueError('Nonlocal Adjust')
            occupied.difference_update(old); occupied.update(new); touched.update(changed)
            counts[op] += 1
    changed = np.asarray(list(touched), dtype=np.int64).reshape(-1,3)
    from models.modules.conditional_patch_policy import packed
    stable = points[~np.isin(packed(points), packed(changed))] if len(changed) else points
    added = np.asarray([p for p in touched if p in occupied],dtype=np.int64).reshape(-1,3)
    final = np.unique(np.concatenate((stable,added)),axis=0)
    return final, counts, requested


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',nargs='+',required=True)
    p.add_argument('--conditions',nargs='+',type=int,default=list(range(6)))
    p.add_argument('--profile-limit',type=int,default=0)
    p.add_argument('--profiles-json',type=Path,
        help='Explicit profile list or per-condition {"AE:SR": [...]} for independent follow-up')
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    from models.utils.config.args import parse_pugan_args
    saved=list(sys.argv)
    sys.argv=['survey','--test_route','True','--mail_notify','False',
              '--log_root',str(opt.out/'logs'),'--out_path',str(opt.out/'checkpoints'),
              '--sparsepcgc_device','cuda','--conditional_rd_metric_threads','2']
    args=parse_pugan_args(argparse.ArgumentParser(),'20261121','initialization_survey')
    sys.argv=saved
    from models.utils.training.compression_conditions import set_condition, SPARSE_CONDITIONS
    from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
    from models.utils.loss.exact_geometry_reference import ExactGeometryReference
    from models.utils.pointcloud.autonomous_context_proposals import canonical_voxel_sha
    from models.utils.pointcloud.autonomous_proposals import _build_autonomous_pool
    from utils.bdrate.io import read_vertices
    selected=(json.loads(opt.profiles_json.read_text()) if opt.profiles_json else profiles()[:opt.profile_limit or None])
    (opt.out/'protocol.json').write_text(json.dumps(dict(training_only=True,
        frames=opt.frames,conditions=opt.conditions,profiles=selected,voxel_size=1.,
        pool='production autonomous legal pool',rate='physical complete geometry streams',
        quality_reference='original unedited GT',selection='finite heuristic survey'),indent=2))
    encoder=_SparsePCGCActualEncoder(args)
    try:
        for frame in opt.frames:
            args._current_input_file=str(Path(frame).resolve())
            points=np.unique(read_vertices(frame)[0].astype(np.int64),axis=0)
            reference=ExactGeometryReference(points)
            source=torch.from_numpy(points.T.copy()).unsqueeze(0)
            sha=canonical_voxel_sha(points)
            for ci in opt.conditions:
                ae,sr=SPARSE_CONDITIONS[ci]
                set_condition(args,dict(scale_ae=ae,scale_sr=sr,voxel_size=1.))
                native=opt.out/(Path(frame).stem+'_ae%d_sr%d.npz'%(ae,sr))
                args._native_codec_context_output=str(native)
                args._native_codec_context_metadata=dict(schema='native_cdf_context_v1',
                    input_voxel_sha256=sha,scale=2**(ae+sr),codec_fingerprint=encoder._codec_cache_fingerprint())
                args._sparsepcgc_force_fresh_actual_encode=True
                baseline=encoder.encode_bits(source[0]);args._native_codec_context_output=''
                args._sparsepcgc_force_fresh_actual_encode=False
                args._autonomous_native_context_path=str(native)
                identity=dict(input_sha256=sha,setting_id='survey:%d:%d'%(ae,sr))
                pools=_build_autonomous_pool(dict(global_voxel_coords=source),args,identity)['operation_edit_units']
                print('READY',frame,ae,sr,{op:len(pools[op]) for op in OPS},flush=True)
                panel=selected['%d:%d'%(ae,sr)] if isinstance(selected,dict) else selected
                for profile in panel:
                    start=time.perf_counter();edited,counts,requested=make_plan(points,pools,profile)
                    measured=encoder.encode_bits(torch.from_numpy(edited.T.copy()))
                    row=dict(frame=frame,ae=ae,sr=sr,voxel_size=1.,profile=profile,
                        original_points=len(points),output_points=len(edited),counts=counts,requested=requested,
                        baseline=baseline,mine=measured,
                        actual_percent=100.*(measured['bit']/baseline['bit']-1.),
                        edit_geometry=reference.measure(edited),seconds=time.perf_counter()-start,
                        edited_sha256=hashlib.sha256(edited.tobytes()).hexdigest())
                    with (opt.out/'actual.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
                    print(json.dumps({k:row[k] for k in ('ae','sr','profile','counts','actual_percent','seconds')}),flush=True)
                del pools
    finally:encoder.close()
    (opt.out/'completed.json').write_text(json.dumps(dict(completed=True)))


if __name__=='__main__': main()
