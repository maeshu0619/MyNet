"""Summarize completed independent experiments, without changing source data."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.summarize_conditional_speed import tensor_differences,METRICS


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def legacy(before,after):
    texts=[next((folder/'log').rglob('*.txt')).read_text().splitlines() for folder in (before,after)]
    result=dict(log_metrics={key:([line for line in texts[0] if line.startswith(key)]==
                                  [line for line in texts[1] if line.startswith(key)]) for key in METRICS})
    states=[]
    for path in sorted(before.glob('step_*.pth')):
        target=after/path.name
        if target.is_file():
            diffs=tensor_differences(torch.load(path,map_location='cpu'),torch.load(target,map_location='cpu'))
            states.append(dict(step=path.stem,differences=diffs))
    result['states']=states
    result['maximum_absolute_difference']=max([d.get('max_absolute_difference',0.) for s in states for d in s['differences']]+[0.])
    return result


def training(folder):
    rows=read_jsonl(folder/'checkpoints/compression_conditions.jsonl')
    groups=defaultdict(list)
    for row in rows:groups[(row['condition']['scale_ae'],row['condition']['scale_sr'])].append(row)
    def measurements(values):
        if not values:return None
        return dict(steps=len(values),actual_percent=float(np.mean([r['actual_percent'] for r in values])),
            geometry=float(np.mean([r['precodec_geometry'] for r in values])),
            negative_steps=sum(r['actual_percent']<0 for r in values),
            below_minus_five=sum(r['actual_percent']<=-5 for r in values),
            decoded_quality_nondegraded=sum(r['mine_d1_mse']<=r['baseline_d1_mse'] for r in values),
            operation_ratios={op:float(np.mean([r['ratios'][op] for r in values])) for op in ('Add','Prune','Adjust')})
    result=dict(all=measurements(rows),conditions={str(k):measurements(v) for k,v in groups.items()})
    grads=read_jsonl(folder/'gradients.jsonl');result['gradients']={}
    for role in grads[0]['modules'] if grads else []:
        module=[r['modules'][role] for r in grads]
        # Probe source losses precede train.py's existing backward-only x10.
        actual=[10*r['actual_sources'].get('actual_compression_policy',{}).get(role,{}).get('l2',0.) for r in grads]
        result['gradients'][role]=dict(actual_compression_l2=float(np.mean(actual)),
            actual_compression_rms=float(np.mean([10*r['actual_sources'].get('actual_compression_policy',{}).get(role,{}).get('rms',0.) for r in grads])),
            backward_l2=float(np.mean([r['stages'].get('backward_before_replacement',{}).get(role,{}).get('l2',0.) for r in grads])),
            after_replacement_l2=float(np.mean([r['stages'].get('after_replacement',{}).get(role,{}).get('l2',0.) for r in grads])),
            before_clip_l2=float(np.mean([r['stages'].get('before_clip',{}).get(role,{}).get('l2',0.) for r in grads])),
            after_clip_l2=float(np.mean([v['clipped']['l2'] for v in module])),
            after_clip_rms=float(np.mean([v['clipped']['rms'] for v in module])),
            update_l2=float(np.mean([v['update_l2'] for v in module])),
            relative_update_mean=(float(np.mean([v['relative_update'] for v in module if v['relative_update'] is not None]))
                                  if any(v['relative_update'] is not None for v in module) else None),
            nonzero_updates=sum(v['update_l2']>0 for v in module),
            clip_fraction=float(np.mean([r['stages'].get('before_clip',{}).get(role,{}).get('l2',0.)>
                r['modules'][role]['clipped']['l2']+1e-6 for r in grads])))
    path=folder/'fixed_validation.json'
    if path.is_file():result['validation']=json.loads(path.read_text())
    else:
        logs=list((folder/'log').rglob('*.txt'))
        values=[json.loads(line.split(': ',1)[1]) for line in logs[0].read_text().splitlines()
                if line.startswith('CompressionConditionValidation: ')] if logs else []
        if values:result['validation']=dict(conditions=values[-6:])
    for value in result.get('validation',{}).get('conditions',[]):
        value['derived_decoded_penalty_percent']=value['fixed_objective']-3*value['value']-150*value['geometry_value']
    if (folder/'completed.json').is_file():result['completion']=json.loads((folder/'completed.json').read_text())
    if (folder/'value_metrics.json').is_file():result['value_metrics']=json.loads((folder/'value_metrics.json').read_text())
    return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=False);root=opt.root
    result=dict(source_before=(root/'head.txt').read_text().strip(),
        legacy_final=legacy(root/'main_before',root/'main_final'),
        legacy_repeat=legacy(root/'main_before',root/'main_control_repeat'))
    names=('control24_v2','joint24_v3','control_warm24','joint_context_warm24',
           'control_seed1_episode','joint_context_seed1_episode','joint_context_no_patch')
    result['runs']={name:training(root/name) for name in names}
    result['calibration']=json.loads((root/'value_context_calibration/summary.json').read_text())
    result['patch_pilot']=read_jsonl(root/'paired_patch_pilot/actual.jsonl')
    result['bd_rate']=json.loads((root/'bd_context_final/summary.json').read_text())
    result['bd_status']=json.loads((root/'bd_context_final/run_status.json').read_text())
    frozen=json.loads((root/'final_source_manifest.json').read_text())
    result['frozen_source_changes']=[name for name,digest in frozen.items()
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
    original=Path('/data/maejima/log/20261116/MyNetwork_train/pretrained/120612_SparsePCGC/267.pth')
    saved=json.loads((root/'joint_context_warm24/warm_start_audit.json').read_text())
    result['original_checkpoint_sha_unchanged']=hashlib.sha256(original.read_bytes()).hexdigest()==saved['sha256']
    vectors=sorted((root/'condition_conflict_audit').glob('source_vectors_*.pth'))
    if len(vectors)==6:
        values=[torch.load(p,map_location='cpu') for p in vectors];result['condition_conflicts']={}
        for role in ('add_where','prune_where','adjust_where','coarse_amount','actor_shared','condition','feature_adapter'):
            cosines=[]
            for a,b in itertools.combinations(values,2):
                x=a['actual_compression_policy'][role];y=b['actual_compression_policy'][role]
                den=x.norm()*y.norm()
                cosines.append(float(torch.dot(x,y)/den) if den>0 else None)
            finite=[v for v in cosines if v is not None]
            result['condition_conflicts'][role]=dict(cosines=cosines,
                negative_pairs=sum(v<0 for v in finite),nonzero_pairs=len(finite),
                minimum=min(finite) if finite else None,maximum=max(finite) if finite else None)
    amount_vectors=sorted((root/'condition_conflict_amount').glob('source_vectors_*.pth'))
    if len(amount_vectors)==6:
        values=[torch.load(p,map_location='cpu') for p in amount_vectors];result['amount_condition_conflicts']={}
        for role in ('coarse_amount','add_amount','prune_amount','adjust_amount','condition_amount'):
            cosines=[]
            for a,b in itertools.combinations(values,2):
                x=a['actual_compression_policy'][role];y=b['actual_compression_policy'][role]
                den=x.norm()*y.norm()
                cosines.append(float(torch.dot(x,y)/den) if den>0 else None)
            finite=[v for v in cosines if v is not None]
            result['amount_condition_conflicts'][role]=dict(cosines=cosines,
                negative_pairs=sum(v<0 for v in finite),nonzero_pairs=len(finite),
                minimum=min(finite) if finite else None,maximum=max(finite) if finite else None)
    base=torch.load(root/'joint_context_warm24/experimental_model.pth',map_location='cpu')['model_state_dict']
    result['fixed_audit_checks']={}
    for name in ('condition_conflict_audit','condition_conflict_amount'):
        values=torch.load(root/name/'experimental_model.pth',map_location='cpu')['model_state_dict']
        rows=read_jsonl(root/name/'checkpoints/compression_conditions.jsonl')
        result['fixed_audit_checks'][name]=dict(state_differences=tensor_differences(base,values),
            frames=sorted(set(r['frame'] for r in rows)),
            conditions=[r['condition'] for r in rows],steps=len(rows))
    (opt.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('Summary:',opt.out/'summary.json')


if __name__=='__main__':main()
