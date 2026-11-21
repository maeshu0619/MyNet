"""Bounded real training, with isolated outputs and non-mutating gradient probes."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--manifest',default='')
    p.add_argument('--source-root',type=Path)
    p.add_argument('--seed-cache',type=Path)
    p.add_argument('--main-route',action='store_true')
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    if opt.seed_cache:shutil.copytree(opt.seed_cache,opt.out/'cache')
    if opt.source_root:
        from experiments.profile_conditional_speed import install_sources
        install_sources(opt.source_root)
    import torch
    import train
    original=train.train
    def run(model,args,loss,writer,plot,notifier=None):
        groups=dict(where_add='actuator.add_voxel_head.',where_prune='actuator.drop_head.',
            where_adjust='actuator.move_voxel_head.',amount_add='actuator.add_amount_head.',
            amount_prune='actuator.drop_amount_head.',amount_adjust='actuator.move_amount_head.',
            amount_coarse='actuator.algorithmic_amount_selector_head.',
            conditional_where='actuator.conditional_where_adapter.',
            conditional_amount='actuator.conditional_amount_adapter.',
            joint_actor='actuator.conditional_joint_actor.',actor='actuator.den6_candidate_actor.')
        selected={role:[p for name,p in model.named_parameters() if name.startswith(prefix) and p.requires_grad]
                  for role,prefix in groups.items()}
        ids={id(p) for ps in selected.values() for p in ps};capture=train.capture_joint_policy_gradients
        actual_capture={}
        def norm(values):return math.sqrt(sum(float(v.detach().double().square().sum()) for v in values if v is not None))
        def observed_capture(*a,**kw):
            snapshot=capture(*a,**kw);by_id={id(p):g for p,g in snapshot}
            actual_capture.clear()
            actual_capture.update({role:norm(by_id.get(id(p)) for p in ps) for role,ps in selected.items()})
            return snapshot
        train.capture_joint_policy_gradients=observed_capture
        adam_step=torch.optim.Adam.step
        def step(optimizer,*a,**kw):
            if not any(id(p) in ids for g in optimizer.param_groups for p in g['params']):
                return adam_step(optimizer,*a,**kw)
            before={k:[p.detach().clone() for p in ps] for k,ps in selected.items()}
            modules={k:dict(policy_capture_l2=actual_capture.get(k),clipped_l2=norm(p.grad for p in ps),
                clipped_rms=norm(p.grad for p in ps)/math.sqrt(max(sum(p.numel() for p in ps),1)),
                active_gradient_rms=norm(p.grad for p in ps)/math.sqrt(max(sum(p.numel() for p in ps if p.grad is not None),1)))
                for k,ps in selected.items()}
            value=adam_step(optimizer,*a,**kw)
            for k,ps in selected.items():
                delta=norm(p.detach()-q for p,q in zip(ps,before[k]));size=norm(before[k])
                modules[k].update(update_l2=delta,relative_update=delta/size if size else None)
            record=dict(step=int(args._global_train_step),modules=modules,
                gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20)
            with (opt.out/'gradients.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            return value
        torch.optim.Adam.step=step
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},opt.out/'initial_model.pth')
        try:return original(model,args,loss,writer,plot,notifier=notifier)
        finally:
            torch.optim.Adam.step=adam_step;train.capture_joint_policy_gradients=capture
            torch.save(dict(model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            args=vars(args)),opt.out/'experimental_model.pth')
    train.train=run
    sys.argv=['train.py','--test_route',str(not opt.main_route),'--max_train_steps',str(opt.steps),
        '--train_full_cloud_val_frames','0','--mail_notify','False',
        '--deterministic','True','--log_root',str(opt.out/'logs'),
        '--out_path',str(opt.out/'checkpoints'),'--surrogate_pretrained_root',str(opt.out/'surrogate_registry')]
    if opt.manifest:sys.argv+=['--conditional_initialization_manifest',opt.manifest]
    for flag,folder in [('point_transformer_feature_disk_cache_dir','features'),
        ('sparsepcgc_actual_gt_disk_cache_dir','actual_gt'),('exact_teacher_cache_root','exact'),
        ('heuristic_guidance_online_cache_dir','online'),('heuristic_guidance_tensor_disk_cache_dir','tensors'),
        ('structure_fixed_disk_cache_dir','structure'),('surrogate_pretrain_cache_dir','surrogate')]:
        sys.argv+=['--'+flag,str(opt.out/'cache'/folder)]
    (opt.out/'command.json').write_text(json.dumps(sys.argv,indent=2))
    os.chdir(ROOT);train.main()
    (opt.out/'completed.json').write_text(json.dumps(dict(steps=opt.steps)))


if __name__=='__main__':main()
