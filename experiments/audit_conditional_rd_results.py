"""Recompute D1 and verify real stream/condition accounting of an existing run.

Precision tolerances validate pc_error textual rounding only. They do NOT
identify distinct PSNR points or alter BD integration.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np
    from scipy.spatial import cKDTree
    from utils.bdrate.io import read_vertices
    rows=[json.loads(x) for x in (args.run/'rd_points.jsonl').read_text().splitlines()]
    if len(rows)!=12 or any(r['status']!='ok' for r in rows):
        raise ValueError('Expected a complete six-condition real measurement run')
    gt=read_vertices(rows[0]['cloud'])[0];tree=cKDTree(gt)
    report=[]
    for row in rows:
        bits=sum(Path(s['path']).stat().st_size*8 for s in row['streams'])
        assert row['bits']==bits
        assert row['bpp']==bits/len(gt)
        assert bits==sum(row[k] for k in ('sopa_main_bits','slne_side_bits','wrapper_bits'))
        side=next(Path(s['path']) for s in row['streams'] if Path(s['path']).name=='geometry.side.bin')
        raw=side.read_bytes();fmt='<8sBId3dIQ'
        magic,ae,sr,v,rx,ry,rz,count,nbytes=struct.unpack(fmt,raw[:struct.calcsize(fmt)])
        assert magic==b'MYSP0001' and count==ae+sr
        assert (ae,sr,v)==tuple(row['parameters'][k] for k in ('scale_ae','scale_sr','voxel_size'))
        assert nbytes*8==row['slne_side_bits']
        rec=read_vertices(row['decoded_path'])[0]
        d1=max(np.mean(cKDTree(rec).query(gt,workers=2)[0]**2),np.mean(tree.query(rec,workers=2)[0]**2))
        psnr=10.*math.log10(3.*row['resolution']**2/d1)
        assert abs(psnr-row['d1_psnr'])<=5.1e-5,(psnr,row['d1_psnr'])
        report.append(dict(series=row['series'],condition=row['parameters'],bits=bits,
                           recomputed_d1_mse=float(d1),recomputed_d1_psnr=psnr,
                           pc_error_d1_psnr=row['d1_psnr'],pc_error_d2_psnr=row['d2_psnr']))
    contexts=[]
    for i,point in enumerate([r['parameters'] for r in rows if r['series']=='MINE']):
        folder=args.run/'cloud_0000'/('network_%02d'%i)
        effective=json.loads((folder/'effective_args.json').read_text())
        assert effective['multi_condition_training']
        assert effective['sparsepcgc_scale_m']==effective['sparsepcgc_native_bit_depth']-point['scale_ae']-point['scale_sr']
        assert all(effective['sparsepcgc_'+k]==point[k] for k in ('scale_ae','scale_sr','voxel_size'))
        provenance=json.loads((folder/'native_context_provenance.json').read_text())
        with np.load(provenance['path'],allow_pickle=False) as data:
            meta=json.loads(str(data['metadata'].reshape(())))
            assert meta['scale']==2**(point['scale_ae']+point['scale_sr'])
            stages=json.loads(str(data['sopa_stages'].reshape(())))
            assert stages and all('sopa_stage_%03d_probability'%j in data for j in range(len(stages)))
            if point['scale_ae']:
                assert data['slne_features'].shape[1]==32 and len(data['slne_features'])>0
                assert float(data['slne_actual_bits'])>0
            else:
                assert float(data['slne_actual_bits'])==0
            contexts.append(dict(condition=point,stage_count=len(stages),ae_latent_observed=bool(point['scale_ae'])))
    status=json.loads((args.run/'run_status.json').read_text())
    assert status['successful_mine_inferences']==6 and status['successful_codec_roundtrips']==12
    assert status['status']=='success',status
    args.output.write_text(json.dumps(dict(measurements=report,native_contexts=contexts,status=status),indent=2))
    print('PASS: 12 D1 recomputations, 12 real stream partitions, 6 separate native-conditioned inferences, D1/D2 BD completion')


if __name__=='__main__':
    main()
