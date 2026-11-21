"""Physical SparsePCGC roundtrip for conditional training, outside codec source.

Reuses the BD evaluation serialization/decode path and the already resident
native models. Returned distortions are measured against Original GT.
"""
import math
from pathlib import Path
import time


def encode_condition(encoder, request):
    from utils.bdrate.learned_worker import sparsepcgc
    import numpy as np
    started = time.perf_counter()
    folder = Path(request['output_dir'])
    point = request['conditional_point']
    settings = request['conditional_settings']
    geometry={}
    def observe(source,decoded):
        geometry.update(source=source,decoded=decoded)
    native = sparsepcgc(dict(source=request['input_file'], folder=str(folder), point=point,
                            settings=settings), encoder=encoder,geometry_observer=observe)
    paths = [Path(p) for p in native['streams']]
    total = sum(p.stat().st_size*8 for p in paths)
    side = paths[1].read_bytes()
    import struct
    _, _, _, _, _, _, _, count, ae_bytes = struct.unpack('<8sBId3dIQ', side[:struct.calcsize('<8sBId3dIQ')])
    # Original datasets may be ASCII PLY; sparsepcgc env lacks plyfile and
    # the existing evaluation fallback supports binary only. Native Open3D
    # reads either representation without quantizing coordinates.
    import open3d as o3d
    try:
        from .exact_geometry_reference import GeometryReferenceCache
    except ImportError:
        from exact_geometry_reference import GeometryReferenceCache
    cache=getattr(encoder,'_conditional_geometry_references',None)
    if cache is None:cache=GeometryReferenceCache();encoder._conditional_geometry_references=cache
    gt_path=Path(request['conditional_gt']).resolve();stat=gt_path.stat()
    identity=(str(gt_path),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    reference=cache.get(identity,lambda:np.asarray(o3d.io.read_point_cloud(str(gt_path)).points))
    metrics = {}
    if settings.get('rd_measure_d2',False):
        try:
            from .conditional_rd_metrics import measure
        except ImportError:
            from conditional_rd_metrics import measure
        # Both consumers read immutable arrays/files. Keep their definitions,
        # but overlap independent exact NN geometry and native MPEG D1/D2.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(reference.measure,geometry['decoded'],workers=2)
            metrics=measure(encoder,request,reference,folder/'decoded.ply')
            quality=future.result()
    else:
        quality=reference.measure(geometry['decoded'],workers=2)
    d1=quality['d1']
    peak = float(settings['resolution'])
    # MPEG point-to-point symmetric worst-direction MSE, peak=3*resolution².
    # D2 is deliberately not invented; full evaluation uses pc_error + normals.
    psnr = 10.*math.log10(3.*peak**2/d1) if d1 > 0 else float('inf')
    result = dict(file_size=total, point_count=len(geometry['source']),
                sparsepcgc_sopa_main_bits=paths[0].stat().st_size*8,
                sparsepcgc_slne_bits=int(ae_bytes)*8,
                sparsepcgc_wrapper_bits=(len(side)-int(ae_bytes))*8,
                sparsepcgc_decoded_d1_mse=d1, sparsepcgc_decoded_d1_psnr=psnr,
                sparsepcgc_decoded_chamfer=quality['chamfer'],
                sparsepcgc_decoded_max_distance=quality['max_distance'],
                sparsepcgc_condition=point, decoded_path=str(folder/'decoded.ply'),
                sparsepcgc_rate_definition=native['rate_definition'],
                encode_time=time.perf_counter()-started)
    result.update(metrics)
    result['encode_time']=time.perf_counter()-started
    return result
