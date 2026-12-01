"""Isolated warm feature-extraction benchmarks, not whole training Step timings."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['legacy','route5'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--points',type=int,default=512)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);device=torch.device(a.device)
    all_coords=torch.cartesian_prod(*(torch.arange(32)for _ in range(3)))
    coordinates=all_coords[torch.randperm(len(all_coords))[:a.points]].to(device)
    n=len(coordinates);pts=coordinates.T.float()[None];details={}
    if a.mode=='legacy':
        from models.utils.config.args import parse_pugan_args
        from models.network import build_network
        sys.argv=['legacy_benchmark','--test_route','1']
        parser=argparse.ArgumentParser();parser.add_argument('--trainORtest',default='train')
        args=parse_pugan_args(parser,'20261201','phase1')
        model=build_network(args).to(device).eval()
        for param in model.encoder.parameters():param.requires_grad_(not args.encoder_0grad)
        def execute():
            features,meta=model._point_transformer_features_for_nodes(pts,[n],cache_key=None,source='uncached_phase1_comparison')
            # The extractor appends policy guidance after constructing its 40ch
            # features. Exclude that policy stage only in this isolated process:
            # an encoder benchmark must not construct/execute a candidate pool.
            from unittest.mock import patch
            with patch('models.modules.voxel_structure_features.build_heuristic_guidance',return_value={}):
                structure=model.structure_analyzer(pts,cache_key=None,full_octree_context={'global_voxel_coords':coordinates})
            details.update(meta)
            return features,structure
        details.update(encoder_parameters=sum(p.numel()for p in model.encoder.parameters()),
            encoder_trainable_parameters=sum(p.numel()for p in model.encoder.parameters()if p.requires_grad),
            model_parameters=sum(p.numel()for p in model.parameters()),model_module_instances=sum(1 for _ in model.modules()),
            feature_adapter_parameters=sum(p.numel()for p in model.point_transformer_feature_adapter.parameters()),
            structure_parameters=sum(p.numel()for p in model.structure_analyzer.parameters()),
            scope='Route1 node-feature adapter + 40ch structural extractor, uncached. Final policy-guidance append mocked out in this benchmark process; existing coarse sampling retained. NOT whole Route1 inference/Step.')
    else:
        from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
        model=HierarchicalSparseEncoder().to(device).eval()
        def execute():return model(coordinates)
        details.update(encoder_parameters=sum(p.numel()for p in model.parameters()),
            encoder_trainable_parameters=sum(p.numel()for p in model.parameters()if p.requires_grad),
            model_module_instances=sum(1 for _ in model.modules()),
            scope='Full occupied X0..X4 with exact 26-neighbor graphs; no sampling, native context absent, policy/codec absent.')
    samples=[]
    with torch.no_grad():
        execute()
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();execute()
            if device.type=='cuda':torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
    data=dict(mode=a.mode,device=a.device,input_points=n,forward_seconds=samples,median_seconds=sorted(samples)[2],
        process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
        CUDA_peak_torch_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda'else None,
        CUDA_memory_note='PyTorch allocated memory only, excludes other processes and non-Torch allocations',**details)
    with a.output.open('x')as f:json.dump(data,f,indent=2)
    print(json.dumps(data))


if __name__=='__main__':main()
