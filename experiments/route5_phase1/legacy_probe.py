"""Before/after legacy config, encoder and zero-edit contracts (no Actual)."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--route',type=int,default=1)
    p.add_argument('--compare-original',action='store_true')
    cli=p.parse_args();torch.set_num_threads(2);torch.manual_seed(42)
    sys.argv=['legacy_probe','--test_route',str(cli.route),'--trainORtest','test' if cli.route==4 else 'train']
    from models.utils.config.args import parse_pugan_args
    parser=argparse.ArgumentParser();parser.add_argument('--trainORtest',default='train')
    args=parse_pugan_args(parser,'20261201','phase1')
    config=json.loads(json.dumps(vars(args),default=str))
    construction_rng=torch.random.get_rng_state()
    if cli.route in (1,4):
        from models.network import build_network
        model=build_network(args).eval()
        points=torch.arange(384,dtype=torch.float32).reshape(1,3,128)%13
        with torch.no_grad():
            t=time.perf_counter();output=model.encoder(points,torch.ones(1,args.encoder_input_dim,128));elapsed=time.perf_counter()-t
        result=dict(config=config,model_type=type(model).__name__,
            parameters=sum(p.numel()for p in model.parameters()),trainable=sum(p.numel()for p in model.parameters()if p.requires_grad),
            encoder_parameters=sum(p.numel()for p in model.encoder.parameters()),
            encoder_trainable=sum(p.numel()for p in model.encoder.parameters()if p.requires_grad),
            encoder_module_instances=sum(1 for _ in model.encoder.modules()),
            model_module_instances=sum(1 for _ in model.modules()),encoder_outputs=output,
            encoder_seconds=elapsed)
    else:
        from models.network import build_network
        model=build_network(args).eval()
        result=dict(config=config,model_type=type(model).__name__,parameters=sum(p.numel()for p in model.parameters()))
    if cli.compare_original:
        import importlib.util
        from types import SimpleNamespace
        source=Path(__file__).resolve().parent/'original/models/network.py'
        spec=importlib.util.spec_from_file_location('models._route5_original_network',source)
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        torch.random.set_rng_state(construction_rng)
        previous=original.build_network(SimpleNamespace(**config)).eval()
        assert tuple(previous.state_dict())==tuple(model.state_dict())
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,previous.state_dict()[name],rtol=0,atol=0,equal_nan=True)
        result['all_initial_parameters_and_buffers_equal']=True
        if hasattr(model,'actuator'):
            gradients=[]
            for m in (previous,model):
                head=m.actuator.drop_head;first=next(x for x in head.modules()if isinstance(x,torch.nn.Conv1d))
                features=torch.linspace(-1,1,first.in_channels*16).reshape(1,first.in_channels,16)
                output=head(features);loss=output.square().mean()
                optimizer=torch.optim.Adam([p for p in head.parameters()if p.requires_grad],lr=.001)
                loss.backward();g=[p.grad.clone()for p in head.parameters()if p.requires_grad]
                optimizer.step();gradients.append(g)
            for a,b in zip(*gradients):torch.testing.assert_close(a,b,rtol=0,atol=0)
            for a,b in zip(previous.actuator.drop_head.parameters(),model.actuator.drop_head.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            result['legacy_prune_where_gradients_and_Adam_update_equal']=True
            result['prune_where_gradient_l2']=float(sum(g.square().sum()for g in gradients[0]).sqrt())
        result['scope']='Exact full initial state, isolated Where head update, zero edit; not Actual/full training convergence'
    # Existing executable plan's zero-edit synthesis must be exactly identity.
    from models.modules.executable_voxel_plan import ExecutableVoxelPlanBuilder,select_executable_plan,apply_selected_executable_plan
    coords=torch.tensor(list(__import__('itertools').product(range(4),repeat=3)),dtype=torch.float32).T.unsqueeze(0)
    builder=ExecutableVoxelPlanBuilder()
    plan=builder.build(coords,torch.zeros(1,1,3,coords.shape[-1]),torch.zeros(1,1,3,dtype=torch.long),
                       torch.tensor([[[0,1,2]]]))
    edited,valid=apply_selected_executable_plan(coords,plan,torch.tensor([0]))
    assert torch.equal(edited[0,:,valid[0]],coords[0].to(edited.dtype))
    result['zero_edit_output']=edited;result['zero_edit_valid']=valid
    torch.save(result,cli.output)
    print(cli.route,result['model_type'],result['parameters'])


if __name__=='__main__':main()
