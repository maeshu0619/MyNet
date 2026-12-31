import csv,datetime,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from . import formal,formal_monitor

class SubmissionTests(unittest.TestCase):
    def test_dated_path_uses_actual_jst_and_configurable_root(self):
        date=datetime.datetime(2026,12,31,9,29,30,tzinfo=datetime.timezone.utc)
        self.assertEqual(formal.dated_path('/tmp/logs',date),Path('/tmp/logs/20261231/MyNet_train/182930'))
    def test_formal_defaults_keep_entire_learning_scope(self):
        p=formal.parser();a=p.parse_args(['--dry-run']);_,s,_=formal.resolve(p,a,['--dry-run'])
        self.assertEqual((s['observer_stage'],s['learn'],s['objective'],s['credit']),('full','joint','bd','rb'))
        self.assertEqual((s['epsilon'],s['epsilon_floor'],s['temperature'],s['amount_sigma_scale']),(.26,.08,1.,1.))
        self.assertEqual((s['curves'],s['horizon_curves'],s['validation_every']),(32,32,8))
    def test_formal_rejects_disabled_validation(self):
        p=formal.parser();args=['--validation-every','0','--dry-run']
        with self.assertRaises(SystemExit):formal.resolve(p,p.parse_args(args),args)
    def test_resume_restores_saved_schedule_and_same_root(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=formal.parser();args=['--run-root',str(root),'--resume','--curves','16']
            cfg=dict(horizon_curves=32,epsilon=.45,epsilon_floor=.08,observer_stage='full',learn='joint',objective='bd',credit='rb',validation_every=0,cache_only_hybrid=False)
            (root/'config.json').write_text(json.dumps(cfg));(root/'submission.json').write_text(json.dumps(dict(diagnostic=True,planned_curves=8,budget_cap=400,reuse_runs=['/old/cache'])))
            r,s,e=formal.resolve(p,p.parse_args(args),args)
            self.assertEqual(r,root);self.assertTrue(e);self.assertTrue(s['diagnostic']);self.assertEqual(s['epsilon'],.45);self.assertEqual(s['curves'],16);self.assertEqual(s['budget'],400)
            bad=args+['--epsilon','.6']
            with self.assertRaises(SystemExit):formal.resolve(p,p.parse_args(bad),bad)
    def test_renderer_keeps_actual_steps_one_loss_observation_and_rng(self):
        row=dict(curve=2,training_step=18,optimizer_updates=2,valid=True,optimization_loss=1.,pg_loss=.5,aux_loss=.3,scorer_loss=1.,ranking_loss=1.25,
            d1=-3.,d2=-4.,j_bd=-3.25,epsilon=.2,temperature=1.,amount_sigma=.04,stage=3,trainable=508102,updated=300,
            updates={'first.root':300},gradient_audit={'first.root':{'total':9505,'trainable':8833,'norm':2.}},
            primary_pg_audit={'first.root':{'norm':1.9,'nonzero':300}},auxiliary_gradient_audit={'first.root':{'norm':.1,'nonzero':100}},
            post_clip_audit={'first.root':{'norm':1.}},optimizer_registration={'first.root':8833},learning_rates={'first':[1e-5]},
            action_counts={'additional_selected':{'Keep':9}},relative_updates={'first.root':.001})
        t=torch.get_rng_state().clone();n=np.random.get_state()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);formal_monitor.render(root,[row],[])
            from PIL import Image
            names=['Loss','Loss_components','Training_BD','Training_BD_Objective','Validation_BD','Validation_BD_Objective','Exploration','Action_distribution','Parameter_updates']
            for name in names:
                with Image.open(root/(name+'.png')) as im:im.verify()
            records=list(csv.DictReader((root/'Episode_metrics.csv').open()))
            self.assertEqual(len(records),1);self.assertEqual(records[0]['training_step'],'18');self.assertEqual(records[0]['curve_loss_observations'],'1')
            self.assertEqual(json.loads((root/'plot_manifest.json').read_text())['validation_positions'],[])
        self.assertTrue(torch.equal(t,torch.get_rng_state()));now=np.random.get_state();self.assertTrue(np.array_equal(n[1],now[1]));self.assertEqual(n[2:],now[2:])

if __name__=='__main__':unittest.main()
