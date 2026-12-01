"""Summarize completed Phase2 measurements, without running a model or codec."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent


def main():
    rows=[];gradients=[]
    for run in ('actual_smoke','resume_smoke','fast_smoke'):
        for line in (HERE/run/'steps.jsonl').read_text().splitlines():
            r=json.loads(line);op=r['operations'];learn=r['learning']
            rows.append(dict(step=r['step']+1,run=run,GT_bits=r['GT_bits'],MINE_bits=r['MINE_bits'],
                rate_percent=r['rate_percent'],CD=r['CD'],objective=learn['objective'],Add=op['Add'],Prune=op['Prune'],
                Add_percent=100.*op['Add']/r['input_voxels'],Prune_percent=100.*op['Prune']/r['input_voxels'],
                requested_budget=op['requested_budget'],realized_charge=op['realized_charge'],
                rejected=op['rejected_sampled_edits'],exhausted=r['support_exhausted'],
                step_seconds=r['step_seconds'],policy_seconds=r['policy_seconds'],
                actual_seconds=r['actual_seconds'],backward_update_seconds=r['backward_update_seconds'],
                pre_clip_L2=learn['gradient_pre_clip_L2'],clipped=learn['clipped']))
            for module,g in learn['gradients'].items():
                gradients.append(dict(step=r['step']+1,module=module,
                    rate_L2=g['rate']['l2'],rate_RMS=g['rate']['rms'],CD_L2=g['CD']['l2'],CD_RMS=g['CD']['rms'],
                    before_clip_L2=g['before_clip']['l2'],before_clip_RMS=g['before_clip']['rms'],
                    after_clip_L2=g['after_clip']['l2'],after_clip_RMS=g['after_clip']['rms'],
                    update_L2=g['update_L2'],relative_update=g['relative_update'],source_cosine=g['rate_CD_cosine']))
    for name,records in [('steps.csv',rows),('gradients.csv',gradients)]:
        with (HERE/name).open('x',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    baseline=json.loads((HERE/'baseline.json').read_text())
    changed=[];missing=[]
    for path,h in baseline['protected'].items():
        p=Path(path)
        if not p.exists():missing.append(path)
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=h:changed.append(str(p.relative_to(ROOT))if ROOT in p.parents else path)
    expected={'models/network.py','models/modules/hierarchical_sparse_encoder.py',
        'models/utils/pointcloud/hierarchical_occupancy.py','models/utils/training/route5_phase1.py',
        'utils/bdrate/learned_worker.py'}
    if missing or set(changed)-expected:raise RuntimeError(('Unexpected protected changes',changed,missing))
    legacy={}
    for route in (1,2,3,4):
        record=torch.load(HERE/('legacy_route%d.pt'%route),map_location='cpu')
        legacy[route]={k:v for k,v in record.items()if k.endswith('_equal')or k in ('model_type','parameters','scope')}
    from models.modules.route5_policy import Route5VoxelEditor
    torch.manual_seed(42);initial=Route5VoxelEditor().state_dict()
    updated={}
    for run,step in [('actual_smoke',1),('fast_smoke',5)]:
        state=torch.load(HERE/run/('step_%06d.pth'%step),map_location='cpu')['model']
        updated[step]={k:float((state[k]-v).norm())for k,v in initial.items()}
    validation={name:json.loads((HERE/'actual_smoke'/name/'validation.json').read_text())for name in ('validation_before','validation_after')}
    result=dict(steps=rows,gradients=gradients,clip_frequency=sum(r['clipped']for r in rows)/len(rows),
        protected_checked=len(baseline['protected']),intentional_changed=changed,unexpected_changes=[],legacy=legacy,
        per_parameter_update_from_initial=updated,
        validation={k:dict(rate_percent=r['rate_percent'],CD=r['CD'],decoded_quality=r['decoded_quality'],
            operations={op:r['operations'][op]for op in ('Add','Prune','Adjust')})for k,r in validation.items()},
        unseen_inference=json.loads((HERE/'unseen_inference/result_0000.json').read_text()),
        encode_only=json.loads((HERE/'encode_only_check/comparison.json').read_text()),
        benchmark={d:json.loads((HERE/('benchmark_%s.json'%d)).read_text())for d in ('cpu','cuda')},
        performance_qualified=False,BD_rate_measured=False)
    with (HERE/'summary.json').open('x')as f:json.dump(result,f,indent=2)
    print('Measured optimizer steps:',len(rows),'clip frequency:',result['clip_frequency'])
    print('Protected:',result['protected_checked'],'intentional changes:',changed)
    print('Per-parameter updates positive:',all(v>0 for d in updated.values()for v in d.values()))


if __name__=='__main__':main()
