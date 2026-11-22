"""Finite coordinate-frame phase study; not a Voxel-editing/Network result.

An integer translation is inverted using the existing MYSP0001 origin field.
The final stream is independently decoded after serializing that origin. All
decoder-required side bytes count toward rate. No codec source is modified.
"""
import argparse
import hashlib
import importlib.util
from itertools import product, permutations
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def canonical_keys(x):
    q=x.astype(np.int64)
    if not np.array_equal(x,q) or (np.abs(q)>=2**20).any():
        raise ValueError('Integral bounded decoded coordinates required for this audit')
    q=q+2**20
    return np.sort((q[:,0]*2**21+q[:,1])*2**21+q[:,2])


def decode_saved(encoder, main, side):
    import torch
    raw=side.read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
    magic,ae,sr,voxel,*tail=struct.unpack(fmt,raw[:size])
    rx,ry,rz,ncounts,nbytes=tail
    if magic not in (b'MYSP0001',b'MYSP0002') or ncounts!=ae+sr:raise ValueError('Invalid side stream')
    permutation=(0,1,2)
    if magic==b'MYSP0002':
        code=raw[size];size+=1
        if code>=6:raise ValueError('Invalid axis-permutation code')
        permutation=list(permutations(range(3)))[code]
    counts=np.frombuffer(raw[size:size+8*ncounts],dtype='<u8').tolist()
    latent=raw[size+8*ncounts:]
    if len(latent)!=nbytes:raise ValueError('Invalid AE stream')
    with torch.inference_mode():
        basic=encoder.coder.basic_coder
        low=basic.decode(basic.unpack_bitstream(str(main)))
        result=encoder.coder.upscale(low,latent if ae else None,counts)
        physical=(result.C[:,1:].cpu().numpy()+np.array([rx,ry,rz]))*voxel
        return physical[:,np.argsort(permutation)]


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frame',type=Path,required=True)
    p.add_argument('--conditions',type=int,nargs='+',default=list(range(6)))
    p.add_argument('--phases-json',type=Path,help='Fixed per-condition phases from training only')
    p.add_argument('--axis-permutations',action='store_true',help='Separate six-axis-permutation experiment, no phase sweep')
    p.add_argument('--permutations-json',type=Path,help='Fixed per-condition axis codes selected on training GT only')
    p.add_argument('--metric',type=Path,default=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'))
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    import torch
    import open3d as o3d
    from types import SimpleNamespace
    from utils.bdrate.io import read_vertices,write_geometry,_ply_module,sha256
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.metrics import evaluate
    codec=ROOT.parent/'compress/octree/SparsePCGC'
    spec=importlib.util.spec_from_file_location('phase_native_encoder',codec/'encoder_multiple.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=SimpleNamespace(device='cuda',mode='dense_lossy',ckptdir=codec/'ckpts/dense/epoch_last.pth',
        ckptdir_sr=codec/'ckpts/dense_1stage/epoch_last.pth',ckptdir_ae=codec/'ckpts/dense_slne/epoch_last.pth')
    encoder=module.SparsePCGCEncoder(cfg)
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
    points=np.asarray(o3d.io.read_point_cloud(str(opt.frame)).points).copy()
    if not np.array_equal(points,np.rint(points)):raise ValueError('This pilot requires integer GT')
    gt=opt.out/'gt.ply';write_geometry(gt,points)
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    normals=opt.out/'gt_normals.ply'
    n=np.asarray(cloud.normals).astype(np.float32)
    if not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-3):raise ValueError('Invalid GT normals')
    _ply_module().write_ply(str(normals),[points,n],['x','y','z','nx','ny','nz'])
    geo_spec=importlib.util.spec_from_file_location('phase_exact_geometry',ROOT/'models/utils/loss/exact_geometry_reference.py')
    geo=importlib.util.module_from_spec(geo_spec);geo_spec.loader.exec_module(geo)
    reference=geo.ExactGeometryReference(points)
    pairs=((1,0),(0,1),(1,1),(0,2),(1,2),(0,3))
    fixed=json.loads(opt.phases_json.read_text()) if opt.phases_json else None
    fixed_axes=json.loads(opt.permutations_json.read_text()) if opt.permutations_json else None
    axes=bool(opt.axis_permutations or fixed_axes is not None)
    if axes and fixed is not None:raise ValueError('Keep phase and orientation experiments separate')
    settings=dict(codec_device='cuda',sp_checkpoint=str(cfg.ckptdir),sp_sr_checkpoint=str(cfg.ckptdir_sr),
        sp_ae_checkpoint=str(cfg.ckptdir_ae))
    (opt.out/'protocol.json').write_text(json.dumps(dict(frame=str(opt.frame),frame_sha256=sha256(opt.frame),
        coordinate_frame_transform=True,voxel_edit_result=False,voxel_size=1.,
        original_points=len(points),normal_convention='Original GT Open3D KNN16 float32',
        checkpoint_sha256={k:sha256(v) for k,v in settings.items() if k.endswith('checkpoint')},
        metric_sha256=sha256(opt.metric),axis_permutation_search=axes,
        orientation_side_information='MYSP0002 adds one uint8 axis code; identity retains MYSP0001',
        phase_selection='fixed training-only panel' if fixed or fixed_axes else 'finite training-frame oracle'),indent=2))
    for ci in opt.conditions:
        ae,sr=pairs[ci];phases=list(product((0,1),repeat=3)) if fixed is None else [(0,0,0),tuple(fixed[str(ci)])]
        phases=list(dict.fromkeys(phases));all_axes=list(permutations(range(3)))
        variants=([((0,0,0),all_axes[i]) for i in (range(6) if fixed_axes is None else list(dict.fromkeys([0,int(fixed_axes[str(ci)])])))]
                  if axes else [(phase,(0,1,2)) for phase in phases])
        for phase,permutation in variants:
            suffix=('axis_%d'%all_axes.index(permutation)) if axes else 'phase_%d%d%d'%phase
            start=time.perf_counter();folder=opt.out/('c%d_%s'%(ci,suffix));folder.mkdir()
            delta=np.asarray(phase,dtype=float);source=folder/'input.ply';write_geometry(source,points[:,permutation]+delta)
            result=sparsepcgc(dict(source=str(source),folder=str(folder),point=dict(scale_ae=ae,scale_sr=sr,voxel_size=1.),settings=settings),encoder=encoder)
            original_side=folder/'geometry.side.bin';raw=original_side.read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
            header=list(struct.unpack(fmt,raw[:size]));header[4:7]=(np.asarray(header[4:7])-delta).tolist()
            orientation=permutation!=(0,1,2)
            if orientation:header[0]=b'MYSP0002'
            side=folder/'geometry.phase_side.bin'
            with side.open('xb') as f:
                f.write(struct.pack(fmt,*header))
                if orientation:f.write(bytes([all_axes.index(permutation)]))
                f.write(raw[size:])
            main=folder/'occupancy.bin'
            decoded=decode_saved(encoder,main,side)
            legacy=read_vertices(folder/'decoded.ply')[0]
            expected=(legacy-delta)[:,np.argsort(permutation)]
            if not np.array_equal(canonical_keys(decoded),canonical_keys(expected)):
                raise RuntimeError('Serialized inverse translation did not reproduce the expected decoded geometry')
            decoded_path=folder/'decoded_physical.ply';write_geometry(decoded_path,decoded)
            metric_folder=folder/'metrics';metric_folder.mkdir()
            metrics=evaluate(gt,decoded_path,metric_folder,str(opt.metric),1023.,str(normals))
            shape=reference.measure(decoded,workers=2)
            row=dict(frame=str(opt.frame),condition_index=ci,ae=ae,sr=sr,phase=list(phase),
                axis_permutation=list(permutation),axis_code=all_axes.index(permutation),axis_metadata_bytes=int(orientation),
                bits=8*(main.stat().st_size+side.stat().st_size),sopa_bits=8*main.stat().st_size,
                side_bits=8*side.stat().st_size,original_points=len(points),bpp=8*(main.stat().st_size+side.stat().st_size)/len(points),
                d1_psnr=metrics['d1_psnr'],d2_psnr=metrics['d2_psnr'],d1_mse=metrics['d1_mse'],d2_mse=metrics['d2_mse'],
                decoded_chamfer=shape['chamfer'],decoded_max_distance=shape['max_distance'],
                decoded_sha256=sha256(decoded_path),streams=[str(main),str(side)],
                inverse_from_serialized_side=True,seconds=time.perf_counter()-start)
            with (opt.out/'actual.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    (opt.out/'completed.json').write_text(json.dumps(dict(completed=True)))


if __name__=='__main__':main()
