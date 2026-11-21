"""Actual MPEG D1/D2 for the True-only decoded-quality teacher.

Normals are estimated from raw training GT using Open3D KNN16, once per GT,
and stored with identity metadata. They are not official CTC normals. The
same canonical normals/peak/duplicate rules are used for Baseline and MINE.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import os
import tempfile
import numpy as np


def measure(encoder, request, reference, decoded):
    import open3d as o3d
    from utils.bdrate.io import write_geometry, _ply_module
    from utils.bdrate.metrics import parse_pc_error
    settings=request['conditional_settings']
    binary=Path(settings['rd_pc_error']).resolve()
    if not binary.is_file():raise FileNotFoundError('MPEG pc_error required for D2: '+str(binary))
    source=Path(request['conditional_gt']).resolve();stat=source.stat()
    identity=(str(source),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,16,o3d.__version__)
    key=hashlib.sha256(repr(identity).encode()).hexdigest()
    root=Path(settings['rd_cache'])/key
    normals=root/'normals.ply';gt=root/'gt.ply'
    if not (normals.is_file() and gt.is_file() and (root/'provenance.json').is_file()):
        root.mkdir(parents=True,exist_ok=True)
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(reference.points.copy())
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
        n=np.asarray(cloud.normals).astype(np.float32)
        if not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n,axis=1),1.,atol=1e-3):
            raise ValueError('GT normal estimation failed; no substitute D2 is produced')
        try:
            with tempfile.TemporaryDirectory(dir=root,prefix='.preparing_') as staging:
                pending_gt=Path(staging)/'gt.ply';pending_normals=Path(staging)/'normals.ply'
                pending_metadata=Path(staging)/'provenance.json'
                write_geometry(pending_gt,reference.points)
                if not _ply_module().write_ply(str(pending_normals),[reference.points,n],['x','y','z','nx','ny','nz']):
                    raise RuntimeError('Cannot persist canonical GT normals')
                pending_metadata.write_text(json.dumps(dict(identity=identity,estimated=True,knn=16,geometry_sha256=hashlib.sha256(reference.points.tobytes()).hexdigest())))
                os.replace(pending_gt,gt);os.replace(pending_normals,normals)
                os.replace(pending_metadata,root/'provenance.json')
        except OSError as error:
            raise RuntimeError(f'RD GT cache write failed at {root}: {error}') from error
    folder=Path(request['output_dir'])
    cmd=[str(binary),'--fileA='+str(gt),'--fileB='+str(decoded),'--inputNorm='+str(normals),
         '--resolution='+str(settings['resolution']),'--singlePass=0','--hausdorff=1',
         '--color=0','--dropdups=2','--neighborsProc=1','--averageNormals=1',
         '--nbThreads='+str(int(settings.get('rd_metric_threads',1)))]
    completed=subprocess.run(cmd,capture_output=True,text=True,timeout=300,check=True)
    (folder/'rd_pc_error.stdout.txt').write_text(completed.stdout)
    values=parse_pc_error(completed.stdout,require_d2=True)
    if 'requested neighbors could not be found' in completed.stdout.lower():
        raise ValueError('MPEG metric has missing neighbors')
    return dict(sparsepcgc_decoded_d1_mse=values['d1_mse'],sparsepcgc_decoded_d1_psnr=values['d1_psnr'],
                sparsepcgc_decoded_d2_mse=values['d2_mse'],sparsepcgc_decoded_d2_psnr=values['d2_psnr'],
                sparsepcgc_rd_normals=str(normals),sparsepcgc_rd_normal_convention='GT Open3D KNN16; canonical float32; pc_error dropdups=2')
