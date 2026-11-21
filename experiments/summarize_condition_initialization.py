"""Summarize measured calibration, retaining PSNR loss and finite-oracle bias."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    if not (opt.run/'completed.json').is_file():raise ValueError('Survey is incomplete')
    rows=[json.loads(s) for s in (opt.run/'actual.jsonl').read_text().splitlines()]
    from models.utils.training.compression_conditions import SPARSE_CONDITIONS
    from models.utils.training.training_rd_curves import equivalent_bits
    from utils.bdrate.curves import bd_rate
    summary=[];baseline_curve=[];rate_winners=[];rd_winners=[]
    for ae,sr in SPARSE_CONDITIONS:
        own=[r for r in rows if (r['ae'],r['sr'])==(ae,sr)]
        if not own:raise ValueError('Missing condition')
        b=own[0]['baseline']
        baseline_curve.append(dict(bits=b['bit'],d1=b['sparsepcgc_decoded_d1_psnr'],d2=b['sparsepcgc_decoded_d2_psnr']))
    manifest=dict(schema='conditional_policy_initialization_v1',training_only=True,dataset='8i',
        source_records=str((opt.run/'actual.jsonl').resolve()),
        source_records_sha256=hashlib.sha256((opt.run/'actual.jsonl').read_bytes()).hexdigest(),
        calibration_frames=sorted(set(r['frame'] for r in rows)),conditions=[],
        selection='min(3*Actual_percent+150*direct_edit_Chamfer) among native profiles; this is an initialization proxy, not the full training loss or BD-rate')
    codec_root=ROOT.parent/'compress/octree/SparsePCGC/ckpts'
    paths=dict(sparsepcgc_ckptdir=codec_root/'dense/epoch_last.pth',
        sparsepcgc_ckptdir_ae=codec_root/'dense_slne/epoch_last.pth',
        sparsepcgc_ckptdir_sr=codec_root/'dense_1stage/epoch_last.pth')
    manifest['codec_checkpoint_sha256']={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}
    for ae,sr in SPARSE_CONDITIONS:
        own=[r for r in rows if (r['ae'],r['sr'])==(ae,sr)]
        for r in own:
            values={};details={}
            for metric in ('d1','d2'):
                q=r['mine']['sparsepcgc_decoded_'+metric+'_psnr']
                ref,status=equivalent_bits(baseline_curve,metric,q)
                details[metric]=status
                if ref is not None:values[metric]=100.*(r['mine']['bit']/ref-1.)
            r['equivalent_quality_rate_percent']=values
            r['equivalent_quality_reference_status']=details
        native=[r for r in own if r['profile']['where']=='native']
        winner=min(native,key=lambda r:3*r['actual_percent']+150*r['edit_geometry']['chamfer'])
        rate_winners.append(winner)
        legal=[r for r in own if len(r['equivalent_quality_rate_percent'])==2]
        rd_winners.append(min(legal,key=lambda r:sum(r['equivalent_quality_rate_percent'].values())) if legal else winner)
        manifest['conditions'].append(dict(ae=ae,sr=sr,voxel_size=1.,native_weight=1.,
            ratios=dict(zip(('Add','Prune','Adjust'),winner['profile']['ratios'])),
            calibration_actual_percent=winner['actual_percent'],profile=winner['profile']['name']))
        b,m=winner['baseline'],winner['mine']
        summary.append(dict(ae=ae,sr=sr,patterns=len(own),selected_profile=winner['profile'],
            actual_percent=winner['actual_percent'],counts=winner['counts'],
            edit_geometry=winner['edit_geometry'],baseline_bits=b['bit'],mine_bits=m['bit'],
            d1_psnr_delta=m['sparsepcgc_decoded_d1_psnr']-b['sparsepcgc_decoded_d1_psnr'],
            d2_psnr_delta=m['sparsepcgc_decoded_d2_psnr']-b['sparsepcgc_decoded_d2_psnr'],
            baseline_d1_mse=b['sparsepcgc_decoded_d1_mse'],mine_d1_mse=m['sparsepcgc_decoded_d1_mse'],
            baseline_d2_mse=b['sparsepcgc_decoded_d2_mse'],mine_d2_mse=m['sparsepcgc_decoded_d2_mse'],
            baseline_decoded_chamfer=b['sparsepcgc_decoded_chamfer'],mine_decoded_chamfer=m['sparsepcgc_decoded_chamfer'],
            baseline_decoded_max_distance=b['sparsepcgc_decoded_max_distance'],mine_decoded_max_distance=m['sparsepcgc_decoded_max_distance'],
            equivalent_quality_rate_percent=winner['equivalent_quality_rate_percent']))
    output=dict(calibration_only=True,frames=manifest['calibration_frames'],measurements=len(rows),
        summary=summary,oracle_bd_rate={},warning='Same-frame best-of-N oracle; no learned generalization or upper bound established')
    for name,winners in [('rate_initialization',rate_winners),('equivalent_quality_oracle',rd_winners)]:
        output['oracle_bd_rate'][name]={metric:bd_rate([r['bits'] for r in baseline_curve],
            [r[metric] for r in baseline_curve],[r['mine']['bit'] for r in winners],
            [r['mine']['sparsepcgc_decoded_'+metric+'_psnr'] for r in winners]) for metric in ('d1','d2')}
    (opt.out/'initialization.json').write_text(json.dumps(manifest,indent=2))
    (opt.out/'summary.json').write_text(json.dumps(output,indent=2))
    (opt.out/'annotated_measurements.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
