"""Route5 dispatcher: default Encoder-only diagnostic, explicit Phase2 modes."""
import argparse
import json
from pathlib import Path
import resource
import time

import torch

from ...modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
from ..config.training_route import parse_training_route
from ..pointcloud.hierarchical_occupancy import load_native_context


def dry_run(coordinates, width=32, max_level=4, native_context=None, device='cpu'):
    torch.manual_seed(42)
    device = torch.device(device)
    model = HierarchicalSparseEncoder(width=width, max_level=max_level).to(device)
    coordinates = coordinates.to(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with torch.no_grad():
        model(coordinates, native_context=native_context)  # Explicit warmup.
        samples=[]
        for _ in range(3):
            if device.type == 'cuda': torch.cuda.synchronize(device)
            t=time.perf_counter(); encoded=model(coordinates, native_context=native_context)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            samples.append(time.perf_counter()-t)
    model.train()
    # This small regression head is a diagnostic, not a Route5 policy or loss.
    head=torch.nn.Linear(width, 1).to(device)
    optimizer=torch.optim.Adam(list(model.parameters())+list(head.parameters()), lr=1e-3)
    before={k:p.detach().clone() for k,p in model.named_parameters()}
    encoded=model(coordinates, native_context=native_context)
    target=torch.sin(encoded.hierarchy.levels[0].coordinates[:, 1:2].float()*.1)
    loss=(head(encoded.level_features[0])-target).square().mean()
    loss.backward()
    gradients={}
    registered={id(p)for g in optimizer.param_groups for p in g['params']}
    for name,p in model.named_parameters():
        if id(p) not in registered or p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.norm()>0:
            raise RuntimeError('Missing, nonfinite, or zero encoder gradient: '+name)
        gradients[name]=dict(l2=float(p.grad.norm()),rms=float(p.grad.square().mean().sqrt()))
    optimizer.step()
    for name,p in model.named_parameters():
        delta=(p.detach()-before[name]).norm()
        if not delta>0 or not torch.isfinite(p).all(): raise RuntimeError('No finite parameter update: '+name)
        gradients[name].update(update_l2=float(delta),relative_update=float(delta/before[name].norm().clamp_min(1e-12)))
    return dict(route=5,phase=1,codec='SparsePCGC',voxel_size=1.,AE=0,SR=2,
        policy_implemented=False,adjust_enabled=False,actual_encodes=0,PSNR_evaluations=0,training_steps=0,
        diagnostic_optimizer_steps=1,diagnostic_loss=float(loss.detach()),
        compression_target_percent=-10.,compression_target_achieved=False,compression_performance_measured=False,
        parameters=sum(p.numel()for p in model.parameters()),trainable_parameters=sum(p.numel()for p in model.parameters()if p.requires_grad),
        learned_blocks=['stem','upward','fusion'],module_instances=sum(1 for _ in model.modules()),
        batch_ids=encoded.hierarchy.batch_ids.tolist(),level_counts=encoded.hierarchy.counts.tolist(),
        level_feature_shapes=[list(x.shape)for x in encoded.level_features],global_shape=list(encoded.global_features.shape),
        warm_forward_seconds=samples,median_forward_seconds=sorted(samples)[1],
        CPU_process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
        CUDA_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None,
        gradients=gradients,notes='One temporary diagnostic head/update; no editing, codec, reward or saved model')


def main(argv=None):
    import sys
    arguments=sys.argv[1:]if argv is None else argv
    if '--route5-design' in arguments or any(x.startswith('--route5-design=') for x in arguments):
        design=next((x.split('=',1)[1]for x in arguments if x.startswith('--route5-design=')),None)
        if design is None:design=arguments[arguments.index('--route5-design')+1]
        if design=='spatial-bundles':
            # 具体的編集配置を条件付ける実験経路。既存方式には適用しない。
            from .route5_spatial_training import main as spatial_main
            return spatial_main(arguments)
        if design=='bundles':
            # 構造Bundle方式は明示設定だけで有効にし、旧X2経路を保持する。
            from .route5_bundle_training import main as bundle_main
            return bundle_main(arguments)
        # 新方式は明示指定時だけ接続し、旧Phase1/2の分岐を保持する。
        from .route5_x2_training import main as x2_main
        return x2_main(arguments)
    if any(x=='--route5-mode'or x.startswith('--route5-mode=')for x in arguments):
        from .route5_training import main as phase2_main
        return phase2_main(arguments)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--test_route',type=parse_training_route,required=True)
    p.add_argument('--route5-input',type=Path,help='Optional PLY of already-integer unit-grid occupied voxels')
    p.add_argument('--route5-native-context',type=Path,help='Optional extended NativeOccupancyRecorder npz for this exact X0')
    p.add_argument('--route5-native-fingerprint',help='Verified fingerprint for legacy observations lacking explicit AE/SR metadata')
    p.add_argument('--route5-output',type=Path,help='New JSON file; never overwrites an existing file')
    p.add_argument('--route5-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--route5-width',type=int,default=32)
    p.add_argument('--route5-max-level',type=int,default=4)
    p.add_argument('--compress',default='SparsePCGC')
    p.add_argument('--sparsepcgc_scale_ae',type=int,default=0)
    p.add_argument('--sparsepcgc_scale_sr',type=int,default=2)
    p.add_argument('--sparsepcgc_voxel_size',type=float,default=1.)
    args=p.parse_args(argv)
    if (args.test_route!=5 or args.compress!='SparsePCGC' or args.sparsepcgc_scale_ae!=0
            or args.sparsepcgc_scale_sr!=2 or args.sparsepcgc_voxel_size!=1.):
        p.error('Phase1 requires explicit Route5, SparsePCGC AE0/SR2/unit grid')
    if args.route5_output and args.route5_output.exists(): p.error('Output exists; use a new JSON filename')
    torch.set_num_threads(2)
    if args.route5_input:
        from utils.bdrate.io import read_vertices
        coordinates=torch.from_numpy(read_vertices(args.route5_input)[0])
    else:
        coordinates=torch.cartesian_prod(*(torch.arange(8)for _ in range(3)))
        coordinates=coordinates[coordinates.sum(1).remainder(5)!=0]
    context=load_native_context(args.route5_native_context,coordinates,expected_fingerprint=args.route5_native_fingerprint) if args.route5_native_context else None
    result=dry_run(coordinates,args.route5_width,args.route5_max_level,context,args.route5_device)
    output=json.dumps(result,indent=2,allow_nan=False)
    if args.route5_output:
        args.route5_output.parent.mkdir(parents=True,exist_ok=True)
        with args.route5_output.open('x')as f:f.write(output+'\n')
    print('Route5 Phase1: Encoder-only dry-run completed; editing/training/Actual NOT executed in this dry-run.')
    print(output)


if __name__=='__main__': main()
