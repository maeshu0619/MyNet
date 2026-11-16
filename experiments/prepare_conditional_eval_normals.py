"""Documented GT-only normal estimation for an isolated D2 integration test.

These are estimated normals, not supplied MPEG reference normals. No decoded
or edited cloud participates. Uses the existing Open3D kNN implementation.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    options=parser.parse_args()
    import numpy as np
    import torch
    from models.utils.loss.utils_loss import estimate_normals_open3d, o3d
    from utils.bdrate.io import read_vertices, save_json, sha256, _ply_module
    from utils.bdrate.metrics import validate_normals
    if options.output.exists():
        raise FileExistsError(options.output)
    if o3d is None:
        raise RuntimeError('Open3D is required; no fallback normal algorithm is substituted')
    xyz,_=read_vertices(options.gt)
    tensor=torch.from_numpy(xyz.T.copy()).unsqueeze(0)
    normals=estimate_normals_open3d(tensor,k=16)[0].T.numpy()
    if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals,axis=1)<.99):
        raise ValueError('Invalid PCA normals')
    if not _ply_module().write_ply(str(options.output),[xyz,normals],['x','y','z','nx','ny','nz']):
        raise RuntimeError('Normal PLY write failed')
    validate_normals(options.gt,options.output)
    save_json(str(options.output)+'.provenance.json',dict(gt=str(options.gt),gt_sha256=sha256(options.gt),
        estimated=True,method='existing estimate_normals_open3d, KDTreeSearchParamKNN',k=16,
        open3d_version=o3d.__version__,original_point_count=len(xyz),
        limitation='Integration test; not claimed to match any published reference-normal convention'))


if __name__=='__main__':
    main()
