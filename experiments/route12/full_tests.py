import copy,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from .full_credit import replacement_credit,policy_loss
from .full_control import ResearchGate
from .bd_control import admissible
from .full_replay import MeasuredReplay,ReplayMiss,CacheOnlyPreview
from .full_credit import conditional_actor_credit

class FullTests(unittest.TestCase):
    def test_counterfactual_credit_is_unbiased_with_independent_conditions(self):
        a=torch.tensor([.2,-.1],requires_grad=True);b=torch.tensor([-.3,.4],requires_grad=True)
        p=a.softmax(0);q=b.softmax(0);cost=torch.tensor([[1.,4.],[3.,-2.]])
        expected=(p[:,None]*q[None,:]*cost).sum();truth=torch.autograd.grad(expected,(a,b),retain_graph=True)
        loss=a.sum()*0
        for i in range(2):
            for j in range(2):
                # Each baseline depends on the OTHER sampled condition only.
                ai=cost[i,j]-cost[0,j];aj=cost[i,j]-cost[i,0]
                loss=loss+(p[i]*q[j]).detach()*(ai*p[i].log()+aj*q[j].log())
        estimate=torch.autograd.grad(loss,(a,b))
        for x,y in zip(truth,estimate):self.assertTrue(torch.allclose(x,y,atol=1e-7))

    def test_actor_anchor_is_not_used_as_basic_baseline(self):
        base=[dict(voxel_size=q,bits=10.) for q in (1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)]
        chosen=[dict(r,bits=8.) for r in base];anchor=[dict(r,bits=9.) for r in base]
        def measure(_,rows):return dict(j_bd=sum(r['bits'] for r in rows))
        with patch('experiments.route12.full_credit.measured',measure):
            first,second,audit=replacement_credit(base,chosen,base,anchor,0.)
        self.assertEqual(first,[-2.]*9);self.assertEqual(second,[-1.]*9)
        x=torch.tensor(1.,requires_grad=True);y=torch.tensor(1.,requires_grad=True)
        l=policy_loss([x]*9,[y]*9,first,second);l.backward()
        self.assertEqual(float(x.grad),-18.);self.assertEqual(float(y.grad),-9.)

    def test_invalid_counterfactual_uses_previous_not_fabricated_bd(self):
        widths=(1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)
        rows=[dict(voxel_size=q,bits=8.) for q in widths];refs=[dict(r,bits=99.) for r in rows]
        def measure(_,points):
            if any(r['bits']==99 for r in points):raise ValueError('invalid')
            return dict(j_bd=-3.)
        with patch('experiments.route12.full_credit.measured',measure):
            a,b,detail=replacement_credit(rows,rows,refs,rows,-2.)
        self.assertEqual(a,[-1.]*9);self.assertEqual(b,[0.]*9)
        self.assertTrue(all(v['fixed']['counterfactual_bd'] is None for v in detail))

    def test_research_release_does_not_adopt_a_bad_model(self):
        gate=ResearchGate(minimum=2,maximum=3)
        gate.evidence={'first.root':True,'second.actor':True}
        self.assertFalse(gate.research(1,True));self.assertTrue(gate.research(2,True))
        gate.evidence={'observer.heads':True}
        self.assertTrue(gate.research(4,True));self.assertEqual(gate.stage,3)
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25);bad=dict(d1=-3.1,d2=-3.9,j_bd=-3.3)
        self.assertFalse(gate.consider(initial,bad,6,True,True)['improved'])
        self.assertFalse(admissible(initial,bad))

    def test_replay_never_fills_unmeasured_values_or_launches_gpu(self):
        # request cannot compute anything, even without constructing a worker.
        with self.assertRaises(ReplayMiss):MeasuredReplay.request(None,dict(op='encode'))
        with self.assertRaises(ReplayMiss):CacheOnlyPreview.start(None)

    def test_normal_score_matches_finite_difference(self):
        # Conditional fine sample is detached in the likelihood, not pathwise.
        mean=torch.tensor(.2,requires_grad=True);sample=torch.tensor(.27);sigma=.03
        lp=torch.distributions.Normal(mean,sigma).log_prob(sample);lp.backward()
        self.assertAlmostEqual(float(mean.grad),float((sample-mean.detach())/sigma**2),places=3)

    def test_conditional_selection_credit_uses_measured_costs_even_when_keep_selected(self):
        widths=(1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)
        rows=[dict(voxel_size=q,bits=10.) for q in widths]
        teachers=[(r,[(dict(id='a'),dict(r,bits=8.)),(dict(id='b'),dict(r,bits=14.))]) for r in rows]
        detail=[dict(epsilon=.3,selection=dict(exploit_index=0)) for _ in rows]
        with patch('experiments.route12.full_credit.measured',lambda _,r:dict(j_bd=sum(x['bits'] for x in r))):
            a,audit=conditional_actor_credit(rows,rows,teachers,detail,[0.]*9)
        self.assertTrue(all(abs(x-.2)<1e-10 for x in a))
        self.assertEqual(audit[0]['measured_counterfactual_costs'],[90.,88.,94.])

    def test_conditional_selection_score_matches_full_enumeration(self):
        logits=torch.tensor([.2,-.3],requires_grad=True);p=logits.softmax(0)
        costs=torch.tensor([[1.,4.],[2.,-3.]]);selection=torch.tensor([[.9,.1],[.1,.9]])
        conditional=(costs*selection).sum(1)
        truth=torch.autograd.grad((p*conditional).sum(),logits,retain_graph=True)[0]
        estimate=torch.autograd.grad((p.detach()*(conditional-2.)*p.log()).sum(),logits)[0]
        self.assertTrue(torch.allclose(truth,estimate,atol=1e-7))

    def test_conditional_credit_does_not_average_rd_points_before_nonlinear_cost(self):
        widths=(1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)
        rows=[dict(voxel_size=q,bits=10.) for q in widths]
        teachers=[(r,[(dict(id='a'),dict(r,bits=8.)),(dict(id='b'),dict(r,bits=14.))]) for r in rows]
        details=[dict(epsilon=.3,selection=dict(exploit_index=0)) for _ in rows]
        # A nonlinear curve functional distinguishes E[J(C)] from J(E[C]).
        with patch('experiments.route12.full_credit.measured',lambda _,r:dict(j_bd=sum(x['bits'] for x in r)**2)):
            values,audit=conditional_actor_credit(rows,rows,teachers,details,[0.]*9)
        self.assertTrue(all(abs(v-38.)<1e-9 for v in values))
        self.assertAlmostEqual(audit[0]['conditional_expected_cost'],8138.)
        self.assertNotAlmostEqual(values[0],90.2**2-90.**2)

    def test_rejected_proposal_retains_its_sampled_likelihood(self):
        from types import SimpleNamespace
        from .full_point import proposals
        class Actor:
            def distribution(self,*a):return torch.tensor([.4,.6],requires_grad=True)
        class Space:
            def propose(self,d,**kwargs):d.pick('family',[[0.]*19,[0.]*19]);return None
        options,draws=proposals(None,None,SimpleNamespace(q=2.,actions=lambda:Space()),Actor(),torch.Generator().manual_seed(4),stochastic=True)
        self.assertEqual(options,[]);self.assertEqual(len(draws),1);self.assertEqual(len(draws[0].logp),1)

    def test_csv_plots_preserve_rng_and_unknown_physical_changes_are_not_zero(self):
        import csv,random,numpy as np
        from PIL import Image
        from .full_monitor import csv_history
        from .full_run import render
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[dict(curve=i,training_step=9*i,stage=1,d1=-3.,d2=-4.,j_bd=-3.25,pg_loss=-i,optimization_loss=-i+.2) for i in (1,2)]
            with (root/'curves.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
            with (root/'validation.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerow(rows[-1])
            records,validation=csv_history(root);self.assertEqual(records[-1]['training_step'],18.)
            state=torch.get_rng_state();nstate=np.random.get_state();pstate=random.getstate()
            render(root,records,validation)
            self.assertTrue(torch.equal(state,torch.get_rng_state()));self.assertTrue(np.array_equal(nstate[1],np.random.get_state()[1]));self.assertEqual(pstate,random.getstate())
            self.assertTrue((root/'optimization_loss.png').is_file());self.assertFalse((root/'greedy_physical_changes.png').exists())
            for path in root.glob('*.png'):
                with Image.open(path) as im:im.verify()

    def test_research_stage_cache_invalidates_on_unfreezing_not_each_frozen_forward(self):
        from types import SimpleNamespace
        from .full_observer import FullObserver
        network=torch.nn.Module();network.encoder=torch.nn.Linear(1,1);network.point_transformer_feature_adapter=torch.nn.Linear(1,1)
        network.args=SimpleNamespace();network.point_transformer_feature_cache={'content':object()};network._point_transformer_feature_cache_bytes=1
        observer=FullObserver.__new__(FullObserver);torch.nn.Module.__init__(observer);observer.network=network;observer.stage=2
        observer.set_stage(2);self.assertIn('content',network.point_transformer_feature_cache)
        observer.set_stage(3);self.assertEqual(network.point_transformer_feature_cache,{});self.assertTrue(network.encoder.weight.requires_grad)

    def test_invalid_horizon_fails_before_run_creation(self):
        import contextlib,io
        from .full_run import main
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'must_not_start'
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main(['--run-root',str(root),'--curves','2','--horizon-curves','1'])
            self.assertFalse(root.exists())

    def test_external_codec_source_guard_rejects_contract_change(self):
        from . import full_codec_guard as guard
        receipt=guard.check();self.assertGreater(len(receipt['sources']),0)
        with patch.object(guard,'PINNED_SOURCES',dict(guard.PINNED_SOURCES,missing_file='not_a_digest')):
            with self.assertRaises(ValueError):guard.check()

    def test_gumbel_prefix_frequencies_match_recorded_temperature_mixture(self):
        import itertools,collections,math
        from types import SimpleNamespace
        from .full_observer import FullObserver
        from models.utils.training.joint_voxel_policy import where_prefix_log_prob
        observer=FullObserver.__new__(FullObserver);torch.nn.Module.__init__(observer)
        observer.network=torch.nn.Module();observer.network.args=SimpleNamespace(_current_input_file='diagnostic',route6_voxel_size=1.75)
        observer.capture=False;observer.stochastic=True;observer.temperature=1.3;observer.band=1;observer.global_fraction=.02;observer.rng=torch.Generator().manual_seed(938)
        initial=torch.tensor([1.2,.4,-.7,float('-inf')]);z=torch.tensor([.0,.1,-.1,float('-inf')])
        observer.refs={observer.input_key():{'Prune':dict(logits=initial,order=torch.tensor([0,1,2]))}}
        counts=collections.Counter();n=12000
        tau=float((initial[0]-initial[2])/6)*observer.temperature
        for i in range(n):
            observer.trace=[];order=observer.order('Prune',z,1);counts[tuple(order[:2].tolist())]+=1
            if i<20:
                temperature=observer.trace[-1]['tau'];lp=where_prefix_log_prob(z[:3],order,2,1.,True,temperature_override=temperature)
                expected=z[order[0]]/temperature-torch.logsumexp(z[:3]/temperature,0)+z[order[1]]/temperature-torch.logsumexp(z[order[1:]]/temperature,0)
                self.assertTrue(torch.allclose(lp,expected,atol=1e-6))
        for a,b in itertools.permutations(range(3),2):
            expected=0.
            for weight,temperature in ((.98,tau),(.02,tau*10)):
                p=(z[:3]/temperature).softmax(0);expected+=weight*float(p[a]*p[b]/(1-p[a]))
            self.assertLess(abs(counts[a,b]/n-expected),.02)

if __name__=='__main__':unittest.main()
