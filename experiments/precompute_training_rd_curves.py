"""Independent Actual GT RD bank. Requires an explicit training split manifest."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--training-manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--full-grid',action='store_true',help='36 measured settings per GT, versus 15 representative settings')
    p.add_argument('--reuse-bank',type=Path,help='Read-only matching Actual GT measurements; output must still be new')
    o=p.parse_args();manifest=json.loads(o.training_manifest.read_text())
    if manifest.get('split')!='training' or not manifest.get('files'):raise ValueError('Explicit training split required')
    o.out.mkdir(parents=True,exist_ok=False)
    from models.utils.config.args import parse_pugan_args
    from models.utils.training.compression_conditions import SPARSE_CONDITIONS,set_condition
    from models.utils.training.training_rd_curves import frame_identity,frame_key,frontier
    from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
    from utils.bdrate.io import read_vertices,sha256
    sys.argv=['RD-bank','--test_route','true','--conditional_design','previous','--conditional_rd_mode','constrained',
        '--mail_notify','false','--sparsepcgc_tmp_dir',str(o.out/'codec_tmp')]
    a=parse_pugan_args(argparse.ArgumentParser(),'20261121','rd_bank')
    points=[dict(voxel_size=v,scale_ae=ae,scale_sr=sr) for ae,sr in SPARSE_CONDITIONS
            for v in ([1.,1.25,1.5,2.,3.,4.] if o.full_grid or (ae,sr)==(0,2) else [1.])]
    if not o.full_grid:
        for (ae,sr),v in zip(SPARSE_CONDITIONS,(1.,1.25,1.5,2.,3.,4.)):
            point=dict(voxel_size=v,scale_ae=ae,scale_sr=sr)
            if point not in points:points.append(point)
    weights={str(Path(v).resolve()):sha256(v) for v in (a.sparsepcgc_ckptdir,a.sparsepcgc_ckptdir_ae,a.sparsepcgc_ckptdir_sr,a.conditional_rd_pc_error)}
    encoder=_SparsePCGCActualEncoder(a);new_encodes=0;reused=0
    try:
        for filename in manifest['files']:
            a._current_input_file=str(Path(filename).resolve())
            xyz=read_vertices(filename)[0].astype(np.float32);rows=[]
            old=None
            if o.reuse_bank and (o.reuse_bank/(frame_key(filename)+'.json')).is_file():
                old=json.loads((o.reuse_bank/(frame_key(filename)+'.json')).read_text())
                if old.get('split')!='training' or old['frame']!=frame_identity(filename) or old['codec_sha256']!=weights:
                    raise ValueError('Historical Actual bank does not match GT/codec/metric')
                if not np.array_equal(xyz,np.trunc(xyz)):raise ValueError('Reuse currently requires the integer GT protocol')
            for point in points:
                set_condition(a,point);start=time.perf_counter()
                cached=next((r for r in old['measurements'] if r['condition']==point),None) if old else None
                if cached is not None:
                    row=dict(cached,reused_actual_from=str(o.reuse_bank));reused+=1
                else:
                    result=encoder.encode_bits(torch.from_numpy(xyz.T.copy()));new_encodes+=1
                    row=dict(condition=point,bits=float(result['bit']),d1=float(result['sparsepcgc_decoded_d1_psnr']),
                        d2=float(result['sparsepcgc_decoded_d2_psnr']),d1_mse=float(result['sparsepcgc_decoded_d1_mse']),
                        d2_mse=float(result['sparsepcgc_decoded_d2_mse']),seconds=time.perf_counter()-start)
                rows.append(row)
                with (o.out/'measurements.jsonl').open('a') as f:f.write(json.dumps(dict(frame=filename,**row))+'\n')
                print(json.dumps(row),flush=True)
            payload=dict(schema='training_GT_RD_v1',split='training',frame=frame_identity(filename),codec_sha256=weights,
                resolution=a.sparsepcgc_psnr_resolution,measurements=rows,frontiers={k:frontier(rows,k) for k in ('d1','d2')},
                normal_convention='GT Open3D KNN16 float32; MPEG pc_error; not official CTC normals',
                source_manifest=str(o.training_manifest.resolve()),source_manifest_sha256=sha256(o.training_manifest))
            with (o.out/(frame_key(filename)+'.json')).open('x') as f:json.dump(payload,f,indent=2)
    finally:encoder.close()
    (o.out/'completed.json').write_text(json.dumps(dict(frames=len(manifest['files']),settings=len(points),new_actual_encodes=new_encodes,reused_actual_encodes=reused)))

if __name__=='__main__':main()
