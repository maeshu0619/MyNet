"""Bounded Phase1/Phase2 encoder comparison plus one shared-policy update."""
import argparse
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.route5_actions import build_menu
from models.utils.training.route5_learning import ActualCDLearner


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7);device=torch.device(args.device)
    source=Path(__file__).parent/'original/models/modules/hierarchical_sparse_encoder.py'
    spec=importlib.util.spec_from_file_location('models.modules._route5_phase1_timing',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    old=mod.HierarchicalSparseEncoder().to(device);new=HierarchicalSparseEncoder().to(device);new.load_state_dict(old.state_dict())
    x=torch.cartesian_prod(*(torch.arange(32)for _ in range(3)));x=x[torch.randperm(len(x))[:8192]].to(device)
    graph=old.prepare_hierarchy(x);observation=new.prepare_observation(x)
    a=old(x,hierarchy=graph);b=new(x,observation=observation)
    max_output=max(float((u-v).abs().max())for u,v in zip(a.level_features,b.level_features))
    a.input_features.tanh().mean().backward();b.input_features.tanh().mean().backward()
    difference=sum(float((p.grad-q.grad).double().square().sum())for p,q in zip(old.parameters(),new.parameters()))**.5
    norm=sum(float(p.grad.double().square().sum())for p in old.parameters())**.5
    assert max_output<1e-5 and difference/max(norm,1e-12)<1e-4
    del a,b
    timings={}
    for name,model in [('phase1',old),('phase2',new)]:
        samples=[]
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            z=model(x,hierarchy=graph)if name=='phase1'else model(x,observation=observation)
            z.input_features.tanh().mean().backward()
            if device.type=='cuda':torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        timings[name]=dict(forward_backward_seconds=samples,median_seconds=sorted(samples)[1],
                          CUDA_peak_MiB=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda'else None)
    model=Route5VoxelEditor().to(device);obs=model.encoder.prepare_observation(x)
    menu=build_menu(obs.hierarchy,.002,32,7);gen=torch.Generator().manual_seed(8)
    action,_=model.act(x,menu,gen,observation=obs)
    learner=ActualCDLearner(model);result=learner.update(action['log_probability'],.5,.001,'synthetic_diagnostic')
    out=dict(device=args.device,input_points=8192,encoder_parameters=sum(p.numel()for p in new.parameters()),
        policy_parameters=sum(p.numel()for p in model.policy.parameters()),max_forward_difference=max_output,
        gradient_relative_L2_difference=difference/max(norm,1e-12),timings=timings,policy_gradient_diagnostic=result,
        CPU_process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
        notes='Synthetic diagnostic cost .5/.001, NOT Actual data/performance; cached fixed topology, fresh learned features')
    with args.output.open('x')as f:json.dump(out,f,indent=2)
    print(args.device,timings)


if __name__=='__main__':main()
