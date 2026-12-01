"""Decode selected saved Plans and measure Original-GT quality, no new encodes."""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.route5_actual import default_settings
from stream_audit import canonical,coordinate_hash


def native(manifest):
    import torch
    task=json.loads(manifest.read_text());settings=default_settings()
    torch.manual_seed(0);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py'
    spec=importlib.util.spec_from_file_location('phase26_decoder',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    encoder=mod.SparsePCGCEncoder(SimpleNamespace(device='cuda',mode='dense_lossy',ckptdir=Path(settings['sp_checkpoint']),
        ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
    for r in task:
        side=Path(r['actual']['streams'][1]).read_bytes();fmt='<8sBId3dIQ';head=struct.calcsize(fmt)
        magic,ae,sr,voxel,x,y,z,n,ae_bytes=struct.unpack(fmt,side[:head])
        if magic!=b'MYSP0001'or(ae,sr,voxel,n,ae_bytes)!=(0,2,1.,2,0):raise ValueError('Unexpected saved condition')
        counts=np.frombuffer(side[head:head+8*n],dtype='<u8').tolist()
        with torch.inference_mode():
            basic=encoder.coder.basic_coder;low=basic.decode(basic.unpack_bitstream(r['actual']['streams'][0]))
            low_hash=coordinate_hash(low.C[:,1:].cpu().numpy())
            rec=encoder.coder.upscale(low,None,counts)
            points=(rec.C[:,1:].cpu().numpy()+np.array([x,y,z]))*voxel
        # Verification outside decoding; source point cloud is not a decoder input.
        expected=coordinate_hash(canonical(read_vertices(r['MINE'])[0])//4)
        if low_hash!=expected:raise ValueError('Decoded X2 differs from encoded occupancy')
        folder=Path(r['destination']);folder.mkdir();write_geometry(folder/'decoded.ply',points)
        save_json(folder/'decode.json',dict(new_encodes=0,new_decodes=1,decoded_X2_sha256=low_hash,
            input_stream_sha256={p:sha256(p)for p in r['actual']['streams']},decoded_points=len(points)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--native',type=Path);args=p.parse_args()
    if args.native:return native(args.native)
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);study=args.study.resolve()
    done=json.loads((study/'completed.json').read_text());selected=[]
    for frame in (0,1):
        rows=[r for r in done['records']+done['ablation']if r['frame']==frame]
        for tag,allowed in [('overall',rows),('CD_limit',[r for r in rows if r['CD']<=.001])]:
            best=min(allowed,key=lambda r:r['MINE_bits'])
            if any(x['case']==best['case']for x in selected):continue
            selected.append(dict(case=best['case'],tag=tag,source=best['source'],frame=frame,actual=best['actual'],
                MINE=str(study/best['case']/'MINE.ply'),destination=str(root/best['case']),rate_percent=best['rate_percent'],CD=best['CD']))
    save_json(root/'decode_manifest.json',selected)
    with(root/'native.stdout.txt').open('x')as out,(root/'native.stderr.txt').open('x')as err:
        subprocess.run(['/home/maejima/miniconda3/envs/sparsepcgc/bin/python','-B',str(Path(__file__).resolve()),'--native',str(root/'decode_manifest.json')],cwd=ROOT,stdout=out,stderr=err,check=True)
    from models.utils.loss.conditional_rd_metrics import measure
    from models.utils.loss.exact_geometry_reference import ExactGeometryReference
    baselines={}
    for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',ROOT/'experiments/route5_phase25/family_actual/observations']:
        for path in parent.glob('*/frame.json'):
            data=json.loads(path.read_text());baselines[data['source']]=data['actual']
    # Use the fresh canonical baseline when available.
    baselines[selected[0]['source']]=json.loads((study/'ordering/canonical_GT/codec/result.json').read_text())
    for r in selected:
        folder=Path(r['destination']);reference=ExactGeometryReference(read_vertices(r['source'])[0])
        settings=dict(rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(root/('frame%d_normals'%r['frame'])),resolution=1023.,rd_metric_threads=1)
        quality={}
        for label,decoded in [('GT',baselines[r['source']]['decoded_path']),('MINE',str(folder/'decoded.ply'))]:
            destination=folder/label;destination.mkdir()
            quality[label]=measure(None,dict(conditional_settings=settings,conditional_gt=r['source'],output_dir=str(destination)),reference,decoded)
        r['quality']=quality
        r['delta_D1_PSNR']=quality['MINE']['sparsepcgc_decoded_d1_psnr']-quality['GT']['sparsepcgc_decoded_d1_psnr']
        r['delta_D2_PSNR']=quality['MINE']['sparsepcgc_decoded_d2_psnr']-quality['GT']['sparsepcgc_decoded_d2_psnr']
        r['decoded_CD']=reference.measure(read_vertices(folder/'decoded.ply')[0])['chamfer']
        save_json(folder/'quality.json',r)
        print(r['case'],r['delta_D1_PSNR'],r['delta_D2_PSNR'],flush=True)
    save_json(root/'completed.json',dict(records=selected,new_encodes=0,new_decodes=len(selected),BD_rate_measured=False,
        normal_convention='shared Original GT Open3D KNN16 estimated normals; pc_error peak1023 dropdups2'))


if __name__=='__main__':main()
