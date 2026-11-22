"""Finite training-frame Actual feasibility study, outside the training loop.

These hand-chosen latent probes are NOT Network predictions, initialization,
or held-out performance. No probe or oracle result is read by inference.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--frame', type=Path, default=Path('/data/maejima/data/ground/8i/longdress/longdress_vox10_1051.ply'))
    opt = p.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    from models.utils.config.args import parse_pugan_args
    from models.utils.training.simple_training import reserved_evaluation_frame
    from models.utils.training.compression_conditions import set_condition, SPARSE_CONDITIONS, condition
    from models.utils.training.simple_codec_context import SimpleCodecContext
    from models.utils.pointcloud.simple_voxel_observation import ObservationCache, WHERE_DIM
    from models.utils.pointcloud.simple_voxel_execution import execute
    from models.utils.cache.original_geometry_cache import OriginalGeometryCache
    from models.utils.loss.exact_geometry_reference import ExactGeometryReference
    from utils.bdrate.io import json_safe
    if reserved_evaluation_frame(opt.frame):
        raise ValueError('Do not use final paper-evaluation frames for action-space calibration')
    sys.argv=['probe','--test_route','3','--mail_notify','false','--train_full_cloud_val_frames','0',
        '--simple_cache_dir',str(opt.cache),'--heuristic_guidance_online_cache_dir',str(opt.native),
        '--out_path',str(opt.out/'checkpoints'),'--log_root',str(opt.out/'logs'),
        '--sparsepcgc_tmp_dir',str(opt.out/'tmp')]
    parser=argparse.ArgumentParser();parser.add_argument('--trainORtest',default='train')
    args=parse_pugan_args(parser,'20261122',opt.out.name)
    torch.set_num_threads(2)
    raw=OriginalGeometryCache(opt.cache).get(opt.frame)
    xyz=torch.from_numpy(raw.T.copy()).unsqueeze(0)
    reference=ExactGeometryReference(raw)
    observations=ObservationCache(args)
    codec=SimpleCodecContext(args)
    quantities=[(.0005,.0005,.00025),(.002,.002,.001),(.006,.003,.001)]
    try:
        for ae,sr in SPARSE_CONDITIONS:
            set_condition(args,dict(scale_ae=ae,scale_sr=sr,voxel_size=1.))
            codec.prepare(xyz,str(opt.frame));base=dict(codec.current_baseline)
            obs=observations.get(raw.astype(np.int64),args._autonomous_native_context_path)
            for profile in ('native_gain','native_per_edit_small_groups'):
                for ratios in quantities:
                    latent=np.zeros(3+3*WHERE_DIM)
                    ratio=np.asarray(ratios)/args.test_route_max_operation_ratio
                    latent[:3]=np.log(ratio/(1.-ratio))
                    weights=latent[3:].reshape(3,WHERE_DIM)
                    weights[:,1 if profile=='native_gain' else 2]=1.
                    if profile.endswith('small_groups'):
                        weights[1,13]=-2.
                    start=time.perf_counter()
                    grid,audit=execute(obs,latent,args.test_route_max_operation_ratio)
                    mine=codec.encode_edited(torch.from_numpy(grid.T.copy()).float())
                    quality=reference.measure(grid,workers=2)
                    row=dict(condition=condition(args),frame=str(opt.frame),profile=profile,ratios=ratios,
                        latent=latent.tolist(),action=audit,baseline=base,mine=mine,edit_geometry=quality,
                        actual_percent=100.*(float(mine['bit'])/float(base['bit'])-1.),seconds=time.perf_counter()-start,
                        teacher_scope='complete executed Plan; training-frame finite probe, not Network output')
                    with (opt.out/'actual.jsonl').open('a') as handle:
                        handle.write(json.dumps(json_safe(row))+'\n')
                    print('AE%d/SR%d %s %s C=%+.5f%%'%(ae,sr,profile,ratios,row['actual_percent']),flush=True)
        (opt.out/'completed.json').write_text(json.dumps(dict(measurements=36,held_out_result=False)))
    finally:
        codec.close()


if __name__=='__main__':
    main()
