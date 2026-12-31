import unittest,math,types
import torch
from . import protocol,entry

class ExplorationTests(unittest.TestCase):
    def args(self,epsilon):
        return types.SimpleNamespace(epsilon=epsilon,epsilon_floor=.08,horizon_curves=32,temperature=1.,exploration_profile='controlled')
    def test_noise_is_identical_when_only_epsilon_changes(self):
        for c in (0,3,8,16,31):
            values=[protocol.schedule(self.args(e),c,True) for e in (.26,.45,.60)]
            self.assertEqual(len({v[1:] for v in values}),1)
            self.assertLessEqual(values[0][0],values[1][0]);self.assertLessEqual(values[1][0],values[2][0])
        self.assertEqual(protocol.schedule(self.args(.60),16,True)[0],.08)
        self.assertEqual(protocol.schedule(self.args(.60),0,False),(0.,1.,.04))
    def test_legacy_law_is_retained_explicitly(self):
        for e in (.26,.45,.60):
            a=self.args(e);a.exploration_profile='legacy'
            for c in (0,3,16):
                epsilon,t,s=protocol.schedule(a,c,True)
                self.assertAlmostEqual(t,.6+.4*epsilon/e)
                self.assertAlmostEqual(s,.015+.025*epsilon/e)
    def test_temperature_and_amount_width_are_independent(self):
        a=self.args(.45);base=protocol.schedule(a,4,True)
        a.temperature=1.35;hot=protocol.schedule(a,4,True)
        self.assertEqual(base[0],hot[0]);self.assertEqual(base[2],hot[2])
        a.temperature=1.;a.amount_sigma_scale=1.5;wide=protocol.schedule(a,4,True)
        self.assertEqual(base[:2],wide[:2]);self.assertAlmostEqual(wide[2],1.5*base[2])
    def test_frozen_control_does_not_recreate_trainable_parameters(self):
        from experiments.route12.full_observer import FullObserver
        observer=FullObserver.__new__(FullObserver);torch.nn.Module.__init__(observer)
        observer.network=torch.nn.Module();observer.network.encoder=torch.nn.Linear(2,2)
        observer.network.point_transformer_feature_adapter=torch.nn.Linear(2,1)
        observer.network.args=types.SimpleNamespace();observer.network.point_transformer_feature_cache={};observer.stage=3
        model=torch.nn.Linear(1,1)
        protocol.install_frozen_stage()
        observer.report44_frozen=True;observer.set_stage(3)
        self.assertFalse(any(p.requires_grad for p in observer.parameters()))
        self.assertTrue(observer.network.args.encoder_0grad)
    def test_adapter_cli_and_source_are_explicit(self):
        a=entry.parser().parse_args(['--run-root','NEW','--epsilon','.6','--series','loot,redandblack,david'])
        self.assertEqual(a.exploration_profile,'controlled')
        self.assertEqual(a.series,'loot,redandblack,david')
        self.assertIn('reports/report44_route12_exploration/protocol.py',entry.manifest())

if __name__=='__main__':unittest.main()
