"""Isolated train.py exercise with actual update/gradient observations.

All output/cache/checkpoint roots are new. This script observes production
backward and optimizer.step; it does not replace losses or selected actions.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--validate', type=int, default=0, help='Fixed held-out frames per condition after training')
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    import torch
    import train as training
    original_train = training.train
    original_adam = torch.optim.Adam.step
    prefix = dict(condition='compression_condition_adapter.',
                  add_where='actuator.add_head.', prune_where='actuator.drop_head.',
                  adjust_where='actuator.move_voxel_head.',
                  add_amount='actuator.add_amount_head.', prune_amount='actuator.drop_amount_head.',
                  adjust_amount='actuator.move_amount_head.', actor='actuator.den6_candidate_actor.',
                  critic='actuator.den6_candidate_critic.')

    def run(model, args, loss, writer, plot, notifier=None):
        selected = {role:[p for n,p in model.named_parameters() if n.startswith(name) and p.requires_grad]
                    for role,name in prefix.items()}
        all_parameters = [p for values in selected.values() for p in values]
        actual_sources = {}
        policy = model.discrete_policy_loss
        def observe_policy(*a, **kw):
            result = policy(*a, **kw)
            sources = getattr(model, '_den6_policy_source_losses', {})
            for source in ('actual_compression_policy','geometry','decoded_quality'):
                objective = sources.get(source)
                if not torch.is_tensor(objective) or not objective.requires_grad:
                    continue
                model.zero_grad(set_to_none=True)
                objective.backward(retain_graph=True)
                gradients = [p.grad for p in all_parameters]
                cursor = 0; record = {}
                for role, params in selected.items():
                    values = gradients[cursor:cursor+len(params)]; cursor += len(params)
                    square = sum(float(g.detach().double().square().sum()) for g in values if g is not None)
                    count = sum(p.numel() for p in params)
                    record[role] = dict(l2=math.sqrt(square), rms=math.sqrt(square/max(count,1)))
                actual_sources[source] = record
                model.zero_grad(set_to_none=True)
            return result
        model.discrete_policy_loss = observe_policy

        def step(optimizer, *a, **kw):
            ids = {id(p) for group in optimizer.param_groups for p in group['params']}
            if not any(id(p) in ids for p in all_parameters):
                return original_adam(optimizer,*a,**kw)
            before = {role:[p.detach().clone() for p in params] for role,params in selected.items()}
            record = dict(step=int(args._global_train_step), actual_sources=dict(actual_sources), modules={})
            for role,params in selected.items():
                norm = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in params if p.grad is not None))
                record['modules'][role] = dict(clipped_gradient_l2=norm,
                    clipped_gradient_rms=norm/math.sqrt(max(sum(p.numel() for p in params),1)))
            result = original_adam(optimizer,*a,**kw)
            for role,params in selected.items():
                change = math.sqrt(sum(float((p.detach()-q).double().square().sum()) for p,q in zip(params,before[role])))
                size = math.sqrt(sum(float(q.double().square().sum()) for q in before[role]))
                record['modules'][role].update(update_l2=change, relative_update=change/size if size else None)
            record['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else 0.
            with (options.out/'gradients.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            return result
        torch.optim.Adam.step = step
        try:
            result = original_train(model,args,loss,writer,plot,notifier=notifier)
            torch.save(dict(model_state_dict=model.state_dict(), args=vars(args)), options.out/'experimental_model.pth')
            torch.save(model.actor_critic_runtime_state_dict(), str(options.out/'experimental_model.pth')+'.actor_critic_runtime.pth')
            restored = torch.load(options.out/'experimental_model.pth',map_location='cpu')
            model.load_state_dict(restored['model_state_dict'],strict=True)
            if options.validate:
                from models.utils.training import train_runtime as runtime
                args.train_full_cloud_val_frames = options.validate
                directories = runtime.collect_seq_dirs2(args.input_dir,dataset_name=args.dataname)
                directories = runtime._limit_training_seq_dirs(directories,args)
                datasets = [(d,runtime.PlyDirDataset(args,d)) for d in directories]
                validation = runtime.run_episode_full_cloud_validation(model=model,args=args,loss=loss,writer=writer,
                    seq_datasets=datasets,episode=0,global_step=options.steps,
                    use_cuda=not args.cpu,use_amp=False,amp_dtype=torch.float16)
                (options.out/'fixed_validation.json').write_text(json.dumps(validation,indent=2))
            return result
        finally:
            torch.optim.Adam.step = original_adam
    training.train = run
    argv = ['train.py','--test_route','True','--dataname','8i','--max_train_steps',str(options.steps),
            '--log_root',str(options.out/'log'),'--out_path',str(options.out/'checkpoints'),
            '--surrogate_pretrained_root',str(options.out/'surrogate_registry'),'--mail_notify','false']
    for flag, folder in [('point_transformer_feature_disk_cache_dir','features'),
                         ('sparsepcgc_actual_gt_disk_cache_dir','actual_gt'),
                         ('exact_teacher_cache_root','exact'),('heuristic_guidance_online_cache_dir','online'),
                         ('heuristic_guidance_tensor_disk_cache_dir','tensors'),
                         ('structure_fixed_disk_cache_dir','structure'),
                         ('surrogate_pretrain_cache_dir','surrogate'),('sparsepcgc_tmp_dir','tmp')]:
        argv += ['--'+flag,str(options.out/'cache'/folder)]
    (options.out/'command.json').write_text(json.dumps(argv,indent=2))
    sys.argv = argv
    os.chdir(ROOT)
    training.main()


if __name__ == '__main__':
    main()
