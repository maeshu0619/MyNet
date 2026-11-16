"""Physical SparsePCGC roundtrip for conditional training, outside codec source.

Reuses the BD evaluation serialization/decode path and the already resident
native models. Returned distortions are measured against Original GT.
"""
import math
from pathlib import Path
import time


def encode_condition(encoder, request):
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.io import read_vertices
    from scipy.spatial import cKDTree
    import numpy as np
    started = time.perf_counter()
    folder = Path(request['output_dir'])
    point = request['conditional_point']
    settings = request['conditional_settings']
    native = sparsepcgc(dict(source=request['input_file'], folder=str(folder), point=point,
                            settings=settings), encoder=encoder)
    paths = [Path(p) for p in native['streams']]
    total = sum(p.stat().st_size*8 for p in paths)
    side = paths[1].read_bytes()
    import struct
    _, _, _, _, _, _, _, count, ae_bytes = struct.unpack('<8sBId3dIQ', side[:struct.calcsize('<8sBId3dIQ')])
    decoded = read_vertices(folder/'decoded.ply')[0]
    # Original datasets may be ASCII PLY; sparsepcgc env lacks plyfile and
    # the existing evaluation fallback supports binary only. Native Open3D
    # reads either representation without quantizing coordinates.
    import open3d as o3d
    gt = np.asarray(o3d.io.read_point_cloud(request['conditional_gt']).points)
    if not len(gt) or not np.isfinite(gt).all():
        raise ValueError('Empty/nonfinite Original GT for decoded-quality teacher')
    forward = cKDTree(decoded).query(gt, workers=2)[0]**2
    reverse = cKDTree(gt).query(decoded, workers=2)[0]**2
    d1 = float(max(forward.mean(), reverse.mean()))
    peak = float(settings['resolution'])
    # MPEG point-to-point symmetric worst-direction MSE, peak=3*resolution².
    # D2 is deliberately not invented; full evaluation uses pc_error + normals.
    psnr = 10.*math.log10(3.*peak**2/d1) if d1 > 0 else float('inf')
    return dict(file_size=total, point_count=len(read_vertices(request['input_file'])[0]),
                sparsepcgc_sopa_main_bits=paths[0].stat().st_size*8,
                sparsepcgc_slne_bits=int(ae_bytes)*8,
                sparsepcgc_wrapper_bits=(len(side)-int(ae_bytes))*8,
                sparsepcgc_decoded_d1_mse=d1, sparsepcgc_decoded_d1_psnr=psnr,
                sparsepcgc_decoded_chamfer=float(forward.mean()+reverse.mean()),
                sparsepcgc_decoded_max_distance=float(np.sqrt(max(forward.max(),reverse.max()))),
                sparsepcgc_condition=point, decoded_path=str(folder/'decoded.ply'),
                sparsepcgc_rate_definition=native['rate_definition'],
                encode_time=time.perf_counter()-started)
