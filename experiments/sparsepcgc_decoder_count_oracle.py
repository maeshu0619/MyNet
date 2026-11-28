"""Finite decoder-count oracle, explicitly NOT a learned/Voxel-editing result.

The source main/AE streams are actually encoded once and kept unchanged.
Alternative point counts are serialized as uint64 in NEW side streams, then
independently decoded and compared with the ORIGINAL physical GT using MPEG.
This isolates cardinality from occupancy changes. A promising setting still
requires a legal fine-Voxel realization before training integration.
"""
import argparse
import importlib.util
import importlib
import json
from pathlib import Path
import struct
import sys
import time
import types
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def mynet_utility(relative):
    # Both repositories have a top-level "models" package. Load only the
    # pure myNet helpers under a private namespace, retaining relative imports
    # without executing the loss package's Network initialization.
    prefix='_count_audit_models'
    for suffix,directory in (('',ROOT/'models'),('.utils',ROOT/'models/utils'),
            ('.utils.loss',ROOT/'models/utils/loss'),('.utils.pointcloud',ROOT/'models/utils/pointcloud')):
        name=prefix+suffix
        if name not in sys.modules:
            module=types.ModuleType(name);module.__path__=[str(directory)];sys.modules[name]=module
    return importlib.import_module(prefix+'.utils.'+relative)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gt',type=Path,required=True)
    parser.add_argument('--native',type=Path,help='Build the previously measured native joint edit profile; omit for GT counts only')
    parser.add_argument('--ae',type=int,default=0)
    parser.add_argument('--sr',type=int,default=1)
    parser.add_argument('--ratios',type=float,nargs='+',default=[.98,.995,1.,1.005,1.02])
    parser.add_argument('--metric',type=Path,default=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'))
    opt=parser.parse_args()
    if opt.ae not in (0,1) or opt.sr not in range(4) or opt.ae+opt.sr<1:
        parser.error('Use a supported lossy AE/SR condition')
    if any(not np.isfinite(v) or not .97<=v<=1.03 for v in opt.ratios):
        parser.error('This bounded study permits count ratios in [.97,1.03]')
    opt.out.mkdir(parents=True,exist_ok=False)
    import torch
    import open3d as o3d
    from utils.bdrate.io import write_geometry,read_vertices,_ply_module,sha256,json_safe
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.metrics import evaluate
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    ExactGeometryReference=mynet_utility('loss.exact_geometry_reference').ExactGeometryReference
    points=np.asarray(o3d.io.read_point_cloud(str(opt.gt)).points).copy()
    if not len(points) or not np.array_equal(points,np.rint(points)):
        raise ValueError('This study requires nonempty integer GT')
    gt=opt.out/'gt.ply';write_geometry(gt,points)
    normal_cloud=o3d.geometry.PointCloud();normal_cloud.points=o3d.utility.Vector3dVector(points)
    normal_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    normals=opt.out/'normals.ply'
    if not _ply_module().write_ply(str(normals),[points,np.asarray(normal_cloud.normals).astype(np.float32)],['x','y','z','nx','ny','nz']):
        raise RuntimeError('Cannot save GT normals')
    rows=np.unique(points.astype(np.int64),axis=0);source_rows=rows
    audit=None
    if opt.native:
        build_observation=mynet_utility('pointcloud.simple_voxel_observation').build_observation
        execute=mynet_utility('pointcloud.simple_voxel_execution').execute
        observation=build_observation(rows,opt.native,65536,21,'balanced_native')
        latent=np.zeros(51);latent[3:].reshape(3,16)[:,1]=1.
        source_rows,audit=execute(observation,latent,.03,[.002,.004,.002])
    reference=ExactGeometryReference(points)
    source_geometry=reference.measure(source_rows,workers=2)
    codec=ROOT.parent/'compress/octree/SparsePCGC'
    spec=importlib.util.spec_from_file_location('count_oracle_encoder',codec/'encoder_multiple.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=SimpleNamespace(device='cuda',mode='dense_lossy',ckptdir=codec/'ckpts/dense/epoch_last.pth',
        ckptdir_ae=codec/'ckpts/dense_slne/epoch_last.pth',ckptdir_sr=codec/'ckpts/dense_1stage/epoch_last.pth')
    encoder=module.SparsePCGCEncoder(cfg)
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
    settings=dict(codec_device='cuda',sp_checkpoint=str(cfg.ckptdir),sp_ae_checkpoint=str(cfg.ckptdir_ae),sp_sr_checkpoint=str(cfg.ckptdir_sr))
    point=dict(voxel_size=1.,scale_ae=opt.ae,scale_sr=opt.sr)
    baseline=opt.out/'baseline';baseline.mkdir()
    sparsepcgc(dict(source=str(gt),folder=str(baseline),point=point,settings=settings),encoder=encoder)
    metric_folder=baseline/'metrics';metric_folder.mkdir()
    baseline_metrics=evaluate(gt,baseline/'decoded.ply',metric_folder,str(opt.metric),1023.,str(normals))
    baseline_bits=sum(p.stat().st_size*8 for p in (baseline/'occupancy.bin',baseline/'geometry.side.bin'))
    source=opt.out/'source';source.mkdir();source_ply=source/'input.ply';write_geometry(source_ply,source_rows)
    sparsepcgc(dict(source=str(source_ply),folder=str(source),point=point,settings=settings),encoder=encoder)
    main=source/'occupancy.bin';raw=(source/'geometry.side.bin').read_bytes()
    fmt='<8sBId3dIQ';size=struct.calcsize(fmt);header=struct.unpack(fmt,raw[:size]);number=int(header[-2])
    counts=np.frombuffer(raw[size:size+8*number],dtype='<u8').copy()
    if not number or counts[0]!=len(source_rows):raise ValueError('Unexpected native count ordering')
    suffix=raw[size+8*number:]
    (opt.out/'protocol.json').write_text(json.dumps(json_safe(dict(role='serialized decoder-count oracle; no Network training or claimed fine-Voxel realization',
        gt=str(opt.gt),gt_sha256=sha256(opt.gt),original_points=len(points),condition=point,
        source_macro_action=audit,source_macro_geometry=source_geometry,
        source_main_sha256=sha256(main),source_ae_payload_sha256=__import__('hashlib').sha256(suffix).hexdigest(),
        baseline_bits=baseline_bits,baseline_metrics=baseline_metrics,
        codec_weights={k:sha256(v) for k,v in settings.items() if k.endswith('checkpoint')},
        native_counts=counts.tolist(),normal_convention='Original GT Open3D KNN16 float32; not official CTC normals')),indent=2))
    targets=list(dict.fromkeys([int(counts[0])]+[round(len(points)*v) for v in opt.ratios]))
    for target in targets:
        started=time.perf_counter();folder=opt.out/('count_%d'%target);folder.mkdir()
        changed=counts.copy();changed[0]=target
        side=folder/'geometry.side.bin'
        with side.open('xb') as handle:handle.write(raw[:size]+changed.tobytes()+suffix)
        decoded=decode_saved(encoder,main,side)
        path=folder/'decoded.ply';write_geometry(path,decoded)
        metric_folder=folder/'metrics';metric_folder.mkdir()
        metrics=evaluate(gt,path,metric_folder,str(opt.metric),1023.,str(normals))
        geometry=reference.measure(decoded,workers=2)
        bits=main.stat().st_size*8+side.stat().st_size*8
        record=dict(role='decoder-count-only oracle, not learned Voxel performance',requested_count=target,decoded_count=len(decoded),
            original_points=len(points),count_ratio=target/len(points),bits=bits,bpp=bits/len(points),
            actual_percent=100*(bits/baseline_bits-1),metrics=metrics,decoded_geometry=geometry,
            transmitted_streams=[str(main),str(side)],counts=changed.tolist(),
            main_sha256=sha256(main),side_sha256=sha256(side),seconds=time.perf_counter()-started)
        with (opt.out/'actual.jsonl').open('a') as handle:handle.write(json.dumps(json_safe(record))+'\n')
        print(json.dumps(json_safe(record)),flush=True)
    (opt.out/'completed.json').write_text(json.dumps(dict(completed=True)))


if __name__=='__main__':main()
