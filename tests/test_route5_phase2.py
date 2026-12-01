"""Finite action laws, legal synthesis and score-function gradients; no Actual mock claims."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy
from models.utils.pointcloud.route5_actions import build_menu,sample_legal_plan,execute_plan,ActionMenu
from models.utils.training.route5_learning import ActualCDLearner,save_checkpoint,restore_checkpoint


def fixture():
    x=torch.cartesian_prod(*(torch.arange(16)for _ in range(3)))
    return x[x.sum(1)%5!=0]


class Route5Phase2Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)

    def test_full_trajectory_probability_and_score_gradient(self):
        budget=torch.tensor([-.2,.3,-.1],dtype=torch.float64,requires_grad=True)
        logits=torch.tensor([.1,-.4,.7],dtype=torch.float64,requires_grad=True)
        probabilities=[];logs=[];costs=[]
        for k in range(3):
            for sequence in itertools.permutations(range(3),k):
                lp=budget.log_softmax(0)[k];legal=list(range(3))
                for i in sequence:
                    lp=lp+logits[i]-torch.logsumexp(logits[legal],0);legal.remove(i)
                cost=sum([-.3,.5,.9][i]for i in sequence)+(1.7 if 0 in sequence and 1 in sequence else 0.)
                probabilities.append(lp.exp());logs.append(lp);costs.append(cost)
        total=sum(probabilities);self.assertAlmostEqual(total.item(),1.,places=12)
        expected=sum(p*c for p,c in zip(probabilities,costs))
        score=sum(p.detach()*(c-.4)*lp for p,c,lp in zip(probabilities,costs,logs))
        a=torch.autograd.grad(expected,(budget,logits),retain_graph=True)
        b=torch.autograd.grad(score,(budget,logits))
        for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)

    def test_stochastic_plan_log_probability_and_legality(self):
        x=fixture();h=build_hierarchy(x);menu=build_menu(h,.03,24,17)
        counts=sorted(set([0]+[max(1,int(menu.maximum_charge*f))for f in (.05,.1,.2,.35,.5,.75,1.)]))
        bl=torch.zeros(len(counts),requires_grad=True);al=torch.linspace(-1,1,len(menu.costs),requires_grad=True)
        seen=set()
        for seed in range(6):
            action=sample_legal_plan(bl,al,menu,torch.Generator().manual_seed(seed))
            edited,ops=execute_plan(h.levels[0].coordinates,menu,action)
            self.assertEqual(ops['Adjust'],0);self.assertLessEqual(ops['realized_charge'],menu.maximum_charge)
            self.assertEqual(len(torch.unique(edited,dim=0)),len(edited))
            self.assertTrue(torch.equal(edited.amin(0),x.amin(0)))
            self.assertTrue(torch.equal(edited.amax(0),x.amax(0)))
            self.assertTrue(torch.isfinite(action['log_probability']))
            seen.add(tuple(action['selected']))
        self.assertGreater(len(seen),1)

    def test_zero_edit_and_no_capacity(self):
        x=fixture();h=build_hierarchy(x);menu=build_menu(h,.03,8,2)
        bl=torch.full((8,),-10.);bl[0]=10.
        # Actual number of unique rounded cardinalities is input dependent.
        from models.utils.pointcloud.route5_actions import amount_choices
        bl=bl[:len(amount_choices(menu.maximum_charge))]
        a=sample_legal_plan(bl,torch.zeros(len(menu.costs)),menu,torch.Generator(),True)
        y,ops=execute_plan(h.levels[0].coordinates,menu,a)
        self.assertEqual(ops['realized_charge'],0)
        self.assertTrue(torch.equal(torch.unique(y,dim=0),h.levels[0].coordinates[:,1:]))

    def test_sampler_log_probability_matches_masked_trajectory(self):
        from models.utils.pointcloud.route5_actions import amount_choices
        h=build_hierarchy(fixture());menu=build_menu(h,.03,12,4)
        choices=amount_choices(menu.maximum_charge)
        bl=torch.linspace(-.4,.7,len(choices),dtype=torch.float64,requires_grad=True)
        al=torch.linspace(-.3,.5,len(menu.costs),dtype=torch.float64,requires_grad=True)
        action=sample_legal_plan(bl,al,menu,torch.Generator().manual_seed(11))
        budget=action['requested_budget'];remaining=budget
        expected=bl.log_softmax(0)[choices.index(budget)]
        available=np.ones(len(menu.costs),dtype=bool)
        for chosen in action['selected']:
            legal=np.flatnonzero(available & (menu.costs<=remaining))
            self.assertIn(chosen,legal)
            expected=expected+al[chosen]-torch.logsumexp(al[torch.tensor(legal)],0)
            remaining-=int(menu.costs[chosen]);available[chosen]=False
            rows=menu.removes[chosen]
            if len(rows):
                for row in rows:
                    available[menu.prune_incidence.get(int(row),[])]=False
                    available[menu.add_incidence.get(int(row),[])]=False
            else:
                anchor=int(menu.anchors[chosen])
                available[menu.prune_incidence.get(anchor,[])]=False
                available[menu.add_incidence.get(anchor,[])]=False
        torch.testing.assert_close(action['log_probability'],expected,atol=1e-12,rtol=1e-12)
        self.assertEqual(action['realized_charge'],budget-remaining)

    def test_shared_policy_and_exact_chain_rule(self):
        model=Route5VoxelEditor();x=fixture();observation=model.encoder.prepare_observation(x)
        self.assertEqual(sum(p.numel()for p in model.encoder.parameters()),7296)
        self.assertEqual(set(model._modules),{'encoder','policy'})
        menu=build_menu(observation.hierarchy,.03,16,0)
        action,_=model.act(observation.hierarchy.levels[0].coordinates,menu,torch.Generator().manual_seed(8),observation=observation)
        params=list(model.parameters());expected=torch.autograd.grad((3.*.7+150.*.01)*action['log_probability'],params,retain_graph=True)
        learner=ActualCDLearner(model,clip=1e8)
        result=learner.update(action['log_probability'],.7,.01,'frame')
        for p,g in zip(params,expected):torch.testing.assert_close(p.grad,g,atol=2e-5,rtol=2e-5)
        for role in ('encoder','policy'):
            self.assertGreater(result['gradients'][role]['before_clip']['l2'],0)
            self.assertGreater(result['gradients'][role]['update_L2'],0)

    def test_checkpoint_rng_and_resume(self):
        x=fixture();model=Route5VoxelEditor();learner=ActualCDLearner(model)
        gen=torch.Generator().manual_seed(29);obs=model.encoder.prepare_observation(x);menu=build_menu(obs.hierarchy,.03,8,0)
        action,_=model.act(obs.hierarchy.levels[0].coordinates,menu,gen,observation=obs)
        learner.update(action['log_probability'],1.,.01,'frame')
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'state.pth';save_checkpoint(path,model,learner,gen,{'codec_sha256':{}},{})
            a,_=model.act(obs.hierarchy.levels[0].coordinates,menu,gen,observation=obs)
            restored=Route5VoxelEditor();other=ActualCDLearner(restored);gen2=torch.Generator()
            restore_checkpoint(path,restored,other,gen2)
            obs2=restored.encoder.prepare_observation(x)
            b,_=restored.act(obs2.hierarchy.levels[0].coordinates,menu,gen2,observation=obs2)
            self.assertEqual(a['selected'],b['selected']);self.assertEqual(a['requested_budget'],b['requested_budget'])
            torch.testing.assert_close(a['log_probability'],b['log_probability'],rtol=0,atol=0)
            self.assertEqual(learner.baselines,other.baselines)

    def test_sparse_neighbor_derivative_and_phase1_equivalence(self):
        from models.modules.hierarchical_sparse_encoder import _SparseNeighborMean
        features=torch.randn(7,3,dtype=torch.float64,requires_grad=True)
        index=torch.randint(-1,7,(7,26))
        self.assertTrue(torch.autograd.gradcheck(lambda f:_SparseNeighborMean.apply(f,index),(features,),eps=1e-6,atol=1e-5))
        import importlib.util
        source=Path(__file__).resolve().parents[1]/'experiments/route5_phase2/original/models/modules/hierarchical_sparse_encoder.py'
        if not source.exists():self.skipTest('Optional Phase1 snapshot not present')
        spec=importlib.util.spec_from_file_location('models.modules._phase2_encoder_reference',source)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        torch.manual_seed(42);reference=old.HierarchicalSparseEncoder()
        from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
        current=HierarchicalSparseEncoder();current.load_state_dict(reference.state_dict())
        x=torch.cartesian_prod(*(torch.arange(18)for _ in range(3)))
        a=reference(x);b=current(x)
        for u,v in zip(a.level_features,b.level_features):torch.testing.assert_close(u,v,rtol=0,atol=0)
        a.input_features.tanh().mean().backward();b.input_features.tanh().mean().backward()
        for p,q in zip(reference.parameters(),current.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=3e-5,atol=2e-6)

    def test_prepared_native_observations_and_noop_capacity(self):
        x=fixture();model=Route5VoxelEditor()
        observation=model.encoder.prepare_observation(x)
        a=model.encoder(x);b=model.encoder(x,observation=observation)
        torch.testing.assert_close(a.input_features,b.input_features,rtol=0,atol=0)
        tiny=torch.tensor([[0,0,0],[1,0,0]])
        h=build_hierarchy(tiny);menu=build_menu(h,.006,8)
        action=sample_legal_plan(torch.zeros(1),torch.empty(0),menu,torch.Generator())
        self.assertEqual(action['requested_budget'],0)


if __name__=='__main__':unittest.main()
