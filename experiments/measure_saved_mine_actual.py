"""Measure an isolated saved MINE against original GT; never update a model."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gt', type=Path, required=True)
    parser.add_argument('--mine', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ae', type=int, default=0)
    parser.add_argument('--sr', type=int, default=2)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    import open3d as o3d
    from utils.bdrate.io import _ply_module, sha256, write_geometry
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.metrics import evaluate

    codec = ROOT.parent / 'compress/octree/SparsePCGC'
    spec = importlib.util.spec_from_file_location('saved_mine_native', codec/'encoder_multiple.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    cfg = SimpleNamespace(device='cuda', mode='dense_lossy', ckptdir=codec/'ckpts/dense/epoch_last.pth',
        ckptdir_sr=codec/'ckpts/dense_1stage/epoch_last.pth', ckptdir_ae=codec/'ckpts/dense_slne/epoch_last.pth')
    encoder = native.SparsePCGCEncoder(cfg)
    for model in (encoder.coder.basic_coder.model, encoder.coder.model_AE, encoder.coder.model_SR):
        model.eval()
    settings = dict(codec_device='cuda', sp_checkpoint=str(cfg.ckptdir),
        sp_sr_checkpoint=str(cfg.ckptdir_sr), sp_ae_checkpoint=str(cfg.ckptdir_ae))
    gt = np.asarray(o3d.io.read_point_cloud(str(opt.gt)).points).copy()
    codec_gt = opt.out/'gt_binary.ply'
    write_geometry(codec_gt, gt)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(gt)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    normals = opt.out/'normals.ply'
    _ply_module().write_ply(str(normals), [gt, np.asarray(cloud.normals).astype(np.float32)],
        ['x', 'y', 'z', 'nx', 'ny', 'nz'])
    geo_spec = importlib.util.spec_from_file_location('saved_mine_geometry', ROOT/'models/utils/loss/exact_geometry_reference.py')
    geo = importlib.util.module_from_spec(geo_spec)
    geo_spec.loader.exec_module(geo)
    reference = geo.ExactGeometryReference(gt)
    rows = []
    for name, source in [('baseline', codec_gt), ('mine', opt.mine)]:
        folder = opt.out/name
        folder.mkdir()
        sparsepcgc(dict(source=str(source), folder=str(folder),
            point=dict(scale_ae=opt.ae, scale_sr=opt.sr, voxel_size=1.), settings=settings), encoder=encoder)
        metric = folder/'metrics'
        metric.mkdir()
        quality = evaluate(codec_gt, folder/'decoded.ply', metric,
            '/data/maejima/log/mynet_tools/pc_error_v0.13.4_release', 1023., str(normals))
        bits = 8*sum((folder/f).stat().st_size for f in ('occupancy.bin', 'geometry.side.bin'))
        rows.append(dict(name=name, source=str(source), source_sha256=sha256(source),
            ae=opt.ae, sr=opt.sr, voxel_size=1., bits=bits, bpp=bits/len(gt),
            quality=quality, decoded_geometry=reference.measure(
                np.asarray(o3d.io.read_point_cloud(str(folder/'decoded.ply')).points), workers=2)))
    result = dict(measurements=rows, actual_percent=100.*(rows[1]['bits']/rows[0]['bits']-1.),
        note='Single-condition Actual comparison, not BD-rate; original GT is the quality reference')
    (opt.out/'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
