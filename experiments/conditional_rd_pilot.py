"""Training-only finite Actual comparison of isotropic patches and RD utilities.

No policy, checkpoint, existing log or codec source is modified. This is a
finite action study, not an oracle bound. Every candidate uses the same cap.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def patch_plan(points,width,cap,seed):
    from models.utils.pointcloud.conditional_patch_geometry import compile_patch,apply_compiled
    rng=np.random.RandomState(seed);occupied=set(map(tuple,points.astype(int)))
    counts=dict(Add=0,Prune=0,Adjust=0);limits={op:cap for op in counts}
    lo,hi=points.min(0),points.max(0)
    touched=set()
    for index in rng.permutation(len(points))[:max(cap*4,512)]:
        origin=points[index].astype(int)//width*width
        if tuple(origin) in touched:continue
        touched.add(tuple(origin))
        old={tuple(origin+v) for v in np.ndindex(width,width,width) if tuple(origin+v) in occupied}
        if not old:continue
        shift=np.eye(3,dtype=int)[rng.randint(3)]*rng.choice([-1,1])
        new={tuple(np.asarray(p)+shift) for p in old}
        if any((np.asarray(p)<=lo).any() or (np.asarray(p)>=hi).any() for p in new):continue
        plan=compile_patch(old,new)
        if sum(counts.values())+sum(map(len,plan.values()))>cap:continue
        apply_compiled(occupied,plan,limits,counts)
        if sum(counts.values())>=cap:break
    return np.asarray(sorted(occupied),np.float32),counts


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frames',nargs='+',default=['/data/maejima/data/ground/8i/longdress/longdress_vox10_1051.ply'])
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    from models.utils.config.args import parse_pugan_args
    sys.argv=['pilot','--test_route','true','--dataname','8i','--mail_notify','false','--sparsepcgc_tmp_dir',str(opt.out/'tmp')]
    args=parse_pugan_args(argparse.ArgumentParser(),'20261120','rd_pilot')
    # Keep this experiment independent of any new default objective/teacher.
    args.conditional_rd_mode='legacy';args.conditional_rd_measure_d2=False
    args.sparsepcgc_decoded_copy_dir=str(opt.out/'decoded')
    from models.utils.training.compression_conditions import set_condition,SPARSE_CONDITIONS
    from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
    from utils.bdrate.io import read_vertices
    from utils.bdrate.metrics import evaluate
    from experiments.prepare_conditional_eval_normals import main as prepare_normals
    encoder=_SparsePCGCActualEncoder(args);rows=[]
    try:
        for frame in opt.frames:
            points=read_vertices(frame)[0].astype(np.float32);args._current_input_file=frame
            normals=opt.out/(Path(frame).stem+'_normals.ply')
            sys.argv=['normals','--gt',frame,'--output',str(normals)];prepare_normals()
            plans={str(w):patch_plan(points,w,int(len(points)*.002),7) for w in (1,2,4,8)}
            plans['noop']=(points,dict(Add=0,Prune=0,Adjust=0))
            for ae,sr in SPARSE_CONDITIONS:
                set_condition(args,dict(scale_ae=ae,scale_sr=sr,voxel_size=1.))
                for name,(edited,counts) in plans.items():
                    started=time.perf_counter();result=encoder.encode_bits(torch.from_numpy(edited.T.copy()))
                    folder=opt.out/(Path(frame).stem+'_%d_%d_%s'%(ae,sr,name));folder.mkdir()
                    metric=evaluate(frame,result['decoded_copy_path'],folder,str(ROOT.parent/'compress/octree/SparsePCGC/extension/pc_error_d'),1023.,str(normals))
                    row=dict(frame=frame,ae=ae,sr=sr,patch=name,counts=counts,original_points=len(points),bits=result['bit'],d1_psnr=metric['d1_psnr'],d2_psnr=metric['d2_psnr'],d1_mse=metric['d1_mse'],d2_mse=metric['d2_mse'],chamfer=result['sparsepcgc_decoded_chamfer'],max_distance=result['sparsepcgc_decoded_max_distance'],seconds=time.perf_counter()-started)
                    rows.append(row)
                    with (opt.out/'actual.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    print(json.dumps(row),flush=True)
    finally:encoder.close()
    (opt.out/'completed.json').write_text(json.dumps(dict(records=len(rows),training_only=True)))

if __name__=='__main__':main()
