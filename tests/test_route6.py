"""Route6の離散尤度、独立性、幾何差分、Actual品質方策勾配の検査。"""
import copy
import itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import unittest
import tempfile
import math
import torch

from models.route6.entry import requested
from models.route6.sampling import sample_joint_amounts, where_prefix_log_prob
from models.route6.geometry import GeometryReference
from models.route6.learning import objective, Learner, rd_slopes


def test_entry():
    for tokens,expected in [(['--test_route','6'],True),(['--test_route=6'],True),
            (['--test_route','1'],False),(['--test_route','True'],False),([],False),
            (['--test_route','6','--test_route','5'],False)]:
        assert requested(tokens) is expected


def test_original_route_aliases_unchanged():
    from models.utils.config.training_route import parse_training_route
    assert [parse_training_route(x)for x in ['False','True','1','2','3','4','5']]==[1,2,1,2,3,4,5]


def test_no_adjust_draw_or_gradient():
    means={k:torch.tensor(.1,requires_grad=True)for k in ['Add','Prune','Adjust']}
    selector=torch.tensor([[1.,2.,1.]]*3,requires_grad=True);gate=torch.zeros(3,requires_grad=True)
    r=sample_joint_amounts(selector,means,gate,torch.tensor([0.,.01,.02]),.03,1.,True,
                          fine_sigma=.1,enabled_operations=('Add','Prune'))
    assert r['ratios']['Adjust'].item()==0 and r['log_probs']['Adjust'].item()==0
    sum(r['log_probs'].values()).backward()
    assert means['Adjust'].grad.item()==0
    assert selector.grad[2].abs().sum()==0 and gate.grad[2]==0
    assert selector.grad[:2].abs().sum()>0


def test_prefix_probability_exact_and_unused_suffix():
    logits=torch.tensor([.2,-.4,.8],requires_grad=True);order=torch.tensor([2,0,1])
    lp=where_prefix_log_prob(logits,order,1,1.,True)
    torch.testing.assert_close(lp,torch.log_softmax(logits,0)[2])
    expected=torch.log_softmax(logits,0)[2]+torch.log_softmax(logits[[0,1]],0)[0]
    torch.testing.assert_close(where_prefix_log_prob(logits,order,2,1.,True),expected)


def test_incremental_d1_includes_unedited_neighbours():
    gt=np.array(list(itertools.product(range(5),repeat=3)),float)
    normals=np.tile([0.,0.,1.],(len(gt),1));base=np.unique(np.rint(gt/2),axis=0)*2
    ref=GeometryReference(gt,normals,base)
    # 1点の削除/追加が複数の非編集GT点の最近傍を変える。
    mine=np.vstack([base[1:],[[1.,1.,1.]]])
    fast=ref.d1(mine);full=ref.d1(mine,False)
    assert fast['affected_GT']>1
    for key in ['d1_mse','CD','max_distance']:assert math.isclose(fast[key],full[key],abs_tol=1e-14)


def test_normal_transfer_zero_and_plane_error():
    gt=np.array(list(itertools.product(range(5),range(5),[0])),float)
    normals=np.tile([0.,0.,1.],(len(gt),1));ref=GeometryReference(gt,normals,gt)
    assert ref.full(gt)['d2_mse']==0
    x=gt.copy();x[:,2]+=.25;v=ref.full(x)
    assert math.isclose(v['d1_mse'],.25**2)
    assert math.isclose(v['d2_mse'],.25**2)


def test_quality_worsening_can_cancel_bits_gain():
    base=dict(d1_mse=1.,d2_mse=.5)
    good=objective(95,100,base,base,dict(d1=.1,d2=.1))
    bad=objective(95,100,dict(d1_mse=1.3,d2_mse=.7),base,dict(d1=.1,d2=.1))
    assert math.isclose(good['Actual_C'],-5.) and good['total']<0
    assert math.isclose(bad['Actual_C'],-5.) and bad['total']>0


def test_actual_quality_gradient_and_resume():
    temp = tempfile.TemporaryDirectory();tmp_path=Path(temp.name)
    m=torch.nn.Linear(2,2,bias=False);named=list(m.named_parameters());l=Learner(m,named,lr=.01,clip=2.)
    logp=torch.log_softmax(m(torch.tensor([1.,.4])),0)[0]
    before=m.weight.detach().clone();cost=dict(rate_term=-.02,decoded_quality_term=.3,edit_geometry_term=.01,total=.29)
    r=l.update(dict(_joint_policy_log_prob=logp),cost,('train_frame',1.))
    assert r['component_gradients']['decoded_quality_term']['l2']>0
    assert r['update']['l2']>0 and not torch.equal(before,m.weight)
    p=tmp_path/'state.pth';l.save(p,{},{})
    n=torch.nn.Linear(2,2,bias=False);l2=Learner(n,list(n.named_parameters()));l2.resume(p)
    assert torch.equal(m.weight,n.weight) and l2.step==1 and l2.baselines==l.baselines
    assert l2.optimizer.param_groups[0]['lr']==l.optimizer.param_groups[0]['lr']
    x=torch.tensor([-.3,.8])
    for learner in [l,l2]:
        lp=torch.log_softmax(learner.model(x),0)[1]
        learner.update(dict(_joint_policy_log_prob=lp),cost,('train_frame',1.))
    assert torch.equal(m.weight,n.weight)and l.step==l2.step==2
    with unittest.TestCase().assertRaises(FileExistsError):l.save(p,{}, {})
    temp.cleanup()


def test_nonmonotonic_training_rd_rejected():
    rows=[dict(voxel_size=i,bits=bits,d1_psnr=q,d2_psnr=q)for i,bits,q in [(1,100,1),(2,200,2),(3,190,3),(4,400,4)]]
    with unittest.TestCase().assertRaises(ValueError):rd_slopes(rows)


def test_role_clip_keeps_small_gradients_and_separates_fine_amount():
    from models.route6.sampling import clip_joint_gradients
    model=torch.nn.Module();model.args=SimpleNamespace(repair_online_decision_grad_max_norm=1.)
    model.actuator=torch.nn.Module()
    model.actuator.add_amount_head=torch.nn.Linear(1,1,bias=False)
    model.actuator.algorithmic_amount_selector_head=torch.nn.Linear(1,1,bias=False)
    model.actuator.operation_gate_head=torch.nn.Linear(1,1,bias=False)
    model.actuator.route6_fine_condition=torch.nn.Parameter(torch.zeros(3))
    model.actuator.add_amount_head.weight.grad=torch.full((1,1),1000.)
    model.actuator.algorithmic_amount_selector_head.weight.grad=torch.full((1,1),.02)
    model.actuator.operation_gate_head.weight.grad=torch.full((1,1),.03)
    model.actuator.route6_fine_condition.grad=torch.full((3,),.01)
    before=model.actuator.operation_gate_head.weight.grad.clone()
    report=clip_joint_gradients(model,2.)
    assert report['autonomous_gradient_groups']['amount_fine']['before']==1000.
    assert model.actuator.add_amount_head.weight.grad.norm()<=1.
    assert torch.equal(model.actuator.operation_gate_head.weight.grad,before)
    assert model.actuator.algorithmic_amount_selector_head.weight.grad.item()==torch.tensor(.02).item()


def test_finetuning_registers_fine_heads_and_freezes_backbone():
    from models.route6.model import configure_finetuning
    model=torch.nn.Module();model.args=SimpleNamespace(sparsepcgc_training_mode='legacy')
    model.encoder=torch.nn.Linear(2,2);model.actuator=torch.nn.Module()
    for name in ['add_amount_head','drop_amount_head','den6_candidate_actor','den6_plan_critic']:
        setattr(model.actuator,name,torch.nn.Linear(2,1))
    names=dict(configure_finetuning(model))
    assert 'actuator.add_amount_head.weight' in names and 'actuator.drop_amount_head.weight' in names
    assert not model.encoder.weight.requires_grad and not model.actuator.den6_plan_critic.weight.requires_grad


def test_packaged_recipe_is_byte_identical_to_provenance():
    import hashlib,json
    root=Path(__file__).resolve().parents[1]/'models/route6'
    provenance=json.loads((root/'recipe_provenance.json').read_text())
    assert hashlib.sha256((root/'base_recipe.json').read_bytes()).hexdigest()==provenance['sha256']


def test_evaluation_export_preserves_numeric_bd_and_inference_rows():
    import json
    from openpyxl import load_workbook
    from models.route6.runtime import Experiment
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);run=Experiment.__new__(Experiment);run.root=root
        report=dict(results=[dict(source='fixture.ply',baseline=[dict(voxel_size=1.,bits=100,bpp=.1,d1_psnr=50.,d2_psnr=51.)],
            mine=[dict(voxel_size=1.,bits=95,bpp=.095,d1_psnr=50.,d2_psnr=51.)],
            BD={m:{'akima':dict(status='ok',bd_rate_percent=-5.,warnings=[])}for m in ['d1','d2']})])
        (root/'inference_validation.json').write_text(json.dumps(report));(root/'steps.jsonl').write_text('')
        run.export();book=load_workbook(root/'results.xlsx',read_only=True,data_only=True)
        points=list(book['Actual RD points'].values);values=list(book['BD results'].values)
        assert len(points)==3
        index=values[0].index('bd_rate_percent')
        assert values[1][index]==-5. and isinstance(values[1][index],(float,int))
        book.close()


def test_adjust_reference_uses_active_operation_mask_not_startup_cli():
    from unittest.mock import patch
    from models.route6.runtime import Experiment
    grid=np.array([[0.,0.,0.],[1.,0.,0.]])
    base=dict(grid=grid,path=Path('fixture.ply'),actual=dict(bits=100,native_context='unused'),
              row=dict(d1_mse=1.,d2_mse=.5,d1_psnr=50.,d2_psnr=51.))
    run=Experiment.__new__(Experiment);run.cli=SimpleNamespace(allow_adjust=False)
    run.args=SimpleNamespace(route6_allow_adjust=True);run.learner=SimpleNamespace(step=0);run.model=None
    run.baseline=lambda source,voxel:base;run.frame=lambda source:dict(xyz=grid)
    debug=dict(selected_counts=dict(Add=0,Prune=0,Adjust=1))
    with tempfile.TemporaryDirectory() as directory,patch('models.route6.runtime.forward',return_value=(grid,debug,None)):
        row,_,_=run.plan(Path('fixture.ply'),1.,Path(directory)/'reference',False)
        assert row['counts']['Adjust']==1


class Route6Tests(unittest.TestCase):
    pass


for _name, _function in list(globals().items()):
    if _name.startswith("test_") and callable(_function):
        setattr(Route6Tests, _name, staticmethod(_function))

del _name, _function


if __name__ == "__main__":
    unittest.main()
