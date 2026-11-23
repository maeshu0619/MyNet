"""Sequential, isolated route-3 checks; no final benchmark or convergence claim.

Run after the unscaled correlation ablation has finished. The 60-step test
repeats one TRAINING frame; a different frame is used for model-selection
validation. The final BD test uses another sequence and cannot update weights.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_simple_verification import run


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    opt=parser.parse_args(); root=opt.root
    python='/home/maejima/miniconda3/envs/myOA/bin/python'
    shared=['--simple_cache_dir',str(root/'simple_shared_cache'),
            '--heuristic_guidance_online_cache_dir',str(root/'native_shared')]
    run([python,'-B','experiments/verify_simple_learning.py','--out',str(root/'final_scaled'),
         '--cache',str(root/'simple_shared_cache'),'--native',str(root/'native_shared'),
         '--steps','60','--correlation','.9','--score-unit','0'],root,'final_scaled')
    for name,steps,resume in [('resume_full',12,''),('resume_prefix',6,''),
            ('resume_suffix',6,str(root/'resume_prefix/checkpoints/simple_route_v1/step_00000006.pth'))]:
        folder=root/name
        command=[python,'-B','train.py','--test_route','3','--max_train_steps',str(steps),
            '--train_full_cloud_val_frames','0','--mail_notify','false','--deterministic','true',
            '--log_root',str(folder/'logs'),'--out_path',str(folder/'checkpoints'),
            '--sparsepcgc_tmp_dir',str(folder/'tmp')]+shared
        if resume:command+=['--simple_resume',resume]
        run(command,root,name)
    import torch
    full=torch.load(root/'resume_full/checkpoints/simple_route_v1/step_00000012.pth',map_location='cpu')
    resumed=torch.load(root/'resume_suffix/checkpoints/simple_route_v1/step_00000012.pth',map_location='cpu')
    differences={k:float((v-resumed['model_state_dict'][k]).abs().max())
                 for k,v in full['model_state_dict'].items() if not torch.equal(v,resumed['model_state_dict'][k])}
    updates_equal=full['training_state']['updates']==resumed['training_state']['updates']
    a=[json.loads(line) for line in (root/'resume_full/checkpoints/simple_route_v1/steps.jsonl').read_text().splitlines()]
    b=[json.loads(line) for name in ('resume_prefix','resume_suffix') for line in
       (root/name/'checkpoints/simple_route_v1/steps.jsonl').read_text().splitlines()]
    metrics=('actual_percent','geometry','baseline_bits','mine_bits','action','latent_mean','latent_std')
    mismatches=[dict(step=x['step'],fields=[k for k in metrics if x[k]!=y[k]]) for x,y in zip(a,b)
                if any(x[k]!=y[k] for k in metrics)]
    with (root/'continued_20261123/resume_comparison.json').open('x') as handle:
        json.dump(dict(different_parameters=differences,condition_updates_equal=updates_equal,
            measured_step_differences=mismatches,steps=len(a)),handle,indent=2)
    if differences or not updates_equal or mismatches:
        raise AssertionError('Resume mismatch; inspect resume_comparison.json')
    gt=root/'continued_20261123/bd_input'
    run([python,'-B','test_BDrate.py','--codec','SparsePCGC','--network-codec','SparsePCGC',
         '--network-dataset','8i','--dataset','route3_diagnostic_not_final_benchmark',
         '--model-date','20261123','--model-time','000000','--model-name','route3_scaled_60_step_diagnostic',
         '--checkpoint',str(root/'final_scaled/checkpoints/simple_route_v1/inference_step_00000060.pth'),
         '--input',str(gt/'gt.ply'),'--normals',str(gt/'normals.ply'),'--d1-d2','--resolution','1023',
         '--output',str(root/'continued_20261123/bd_evaluation'),
         '--sparse-python','/home/maejima/miniconda3/envs/sparsepcgc/bin/python','--codec-device','cuda'],
        root,'route3_bd_diagnostic')
    with (root/'continued_20261123/completed.json').open('x') as handle:
        json.dump(dict(complete=True,sanity_training_steps=60,resume_steps=12,
            final_benchmark=False,convergence_verified=False),handle)


if __name__=='__main__':main()
