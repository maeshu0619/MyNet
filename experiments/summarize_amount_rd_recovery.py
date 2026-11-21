"""Aggregate real measurements and separately labelled schedule-only checks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def schedule():
    from models.utils.training.compression_conditions import select_training_condition
    from models.utils.training.conditional_progress import ConditionalProgress
    from models.modules.conditional_plan_value import condition_index
    t=ConditionalProgress();t.triple_updates={}
    a=SimpleNamespace(conditional_design='recovered',conditional_voxel_sizes=[1.,1.25,1.5,2.,3.,4.],
        conditional_voxel_expand_updates=300,conditional_adaptive_sampling=True,sparsepcgc_native_bit_depth=10,
        sparsepcgc_pos_quantscale=1,_fixed_episode_steps=100,seed=0,_conditional_progress=t,
        conditional_broad_observations=1200,conditional_refine_observations=3600)
    first={}
    for step in range(12000):
        select_training_condition(a,step);c=condition_index(a)
        key=(a.sparsepcgc_scale_ae,a.sparsepcgc_scale_sr,a.sparsepcgc_voxel_size)
        first.setdefault(key,step)
        t.counts[c]+=1;t.optimizer_updates[c]+=1;t.triple_updates[key]=t.triple_updates.get(key,0)+1
    return dict(control_flow_only=True,new_actual_evaluations=0,new_model_updates=0,
        simulated_iterations=12000,condition_count=len(first),
        first_exposure={str(k):v for k,v in first.items()},exposures={str(k):v for k,v in t.triple_updates.items()})


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    from experiments.summarize_conditional_rd_extension import run
    e=a.root;previous=Path('/data/maejima/log/independent_experiments/20261120_conditional_rd_wh7j4lgl')
    data=dict(before_commit=(e/'head.txt').read_text().strip(),current=run(e/'final6'),
        previous_external_control=run(previous/'control6'),previous_external_small_joint=run(previous/'final_joint_rd6'),
        external_controls_are_previous_session=True,schedule=schedule(),
        false_comparison=json.loads((e/'false_comparison_final.json').read_text()))
    rows=[json.loads(v) for v in (e/'final6/checkpoints/compression_conditions.jsonl').read_text().splitlines()]
    data['operation_audit']=[dict(step=r['step'],condition=r['condition'],counts=r['counts'],
        requested=r['joint_actor']['requested_counts'],utilization=r['joint_actor']['budget_utilization'],
        attempted=r['joint_actor']['attempted'],rejected=r['joint_actor']['rejection_reasons'],
        allocations=r['joint_actor']['allocations'],forward_seconds=r['joint_actor']['forward_seconds'],
        rd_reference=r['rd_objective']['rd_reference']) for r in rows]
    for name,path in [('bd','bd_grid_verified/summary.json'),('bd_status','bd_grid_verified/run_status.json'),
                      ('false_repeat','false_repeat_comparison.json'),
                      ('false_current_source_repeat','false_current_repeat_comparison.json'),
                      ('native_grid_causal_measurement','native_grid_actual/summary.json'),
                      ('bd_gap_decomposition','bd_gap_decomposition.json'),
                      ('bd_interpolation_sensitivity','bd_pchip_sensitivity.json'),
                      ('training_rd_bank_15','training_rd_bank15/completed.json'),
                      ('quantization_no_edit_geometry','quantization_geometry_floor.json'),
                      ('inference_recheck','inference_recheck_result.json'),
                      ('post_bd_source_review','post_bd_change_review.json')]:
        f=e/path
        if f.is_file():data[name]=json.loads(f.read_text())
    data['additional_float_training']={name:run(e/name) for name in ('float_train2','centered_float2')}
    data['additional_float_training']['comparison_scope']=(
        'Same starting model/seed/frames/conditions. No-edit baseline changes the score-function '
        'estimator, not forward losses. Cached measurements differ: elapsed time is not a speed comparison. '
        'Neither two-step checkpoint was used for the reported BD-rate.')
    source_rows=[]
    for name in ('float_train2','centered_float2'):
        for text in (e/name/'gradients.jsonl').read_text().splitlines():
            g=json.loads(text)
            for source,modules in g['actual_sources'].items():
                for role,values in modules.items():
                    if not isinstance(values,dict):continue
                    source_rows.append(dict(run=name,step=g.get('step'),source=source,module=role,
                        loss_probe_l2=values.get('l2'),loss_probe_rms=values.get('rms'),
                        backward_scale=10))
    if source_rows:
        with (a.out/'float_gradient_sources.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(source_rows[0]));w.writeheader();w.writerows(source_rows)
    frozen=json.loads((e/'evaluation_source_manifest_grid.json').read_text())
    data['changed_evaluation_sources']=[p for p,h in frozen.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    audit=json.loads((e/'final6/warm_start_audit.json').read_text())
    data['original_checkpoint_unchanged']=hashlib.sha256(Path(audit['path']).read_bytes()).hexdigest()==audit['sha256']
    (a.out/'summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
    gradients=[]
    for module,g in data['current']['gradients'].items():
        row=dict(module=module)
        for k,v in g.items():
            if isinstance(v,dict):row.update({k+'_'+j:n for j,n in v.items()})
            else:row[k]=v
        gradients.append(row)
    with (a.out/'gradients.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(gradients[0]));w.writeheader();w.writerows(gradients)
    print(a.out/'summary.json')

if __name__=='__main__':main()
