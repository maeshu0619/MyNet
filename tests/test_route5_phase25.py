"""Opt-in proposal coverage, exact native binding and unchanged legacy action law."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch

from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy,NativeSOPAContext
from models.utils.pointcloud.route5_actions import build_menu,build_context_menu,prepare_support,sample_legal_plan,execute_plan,amount_choices
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.training.route5_learning import ActualCDLearner,save_checkpoint,restore_checkpoint


class Phase25Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        xyz=torch.cartesian_prod(*(torch.arange(24)for _ in range(3)))
        self.x=xyz[xyz.sum(1)%5!=0];self.h=build_hierarchy(self.x);self.support=prepare_support(self.h)
        occupied=self.h.levels[2].coordinates
        # Explicit synthetic observations are test inputs, not Actual measurements.
        probability=torch.tensor([.05,.3,.7,.97])[torch.arange(len(occupied))%4]
        self.context=NativeSOPAContext(self.h.levels[0].coordinates.clone(),{2:(occupied,probability,torch.ones(len(occupied)))})

    def test_strata_cover_all_four_probability_ranges_without_rank_prior(self):
        menu=build_context_menu(self.h,self.context,self.support,.03,32,7)
        p=menu.descriptors[(torch.tensor(menu.levels)==2),14].numpy()
        self.assertTrue(all(np.histogram(p,[0,.1,.5,.9,1.01])[0]>0))
        self.assertLessEqual(len(p),32)
        again=build_context_menu(self.h,self.context,self.support,.03,32,7)
        np.testing.assert_array_equal(menu.targets,again.targets)
        self.assertEqual(sum(p.numel()for p in Route5VoxelEditor().parameters()),18112)

    def test_wrong_context_is_rejected(self):
        context=NativeSOPAContext(self.context.source_coordinates+torch.tensor([0,1,0,0]),self.context.observations)
        with self.assertRaisesRegex(ValueError,'exact canonical GT'):build_context_menu(self.h,context,self.support,.03,16,2)

    def test_opt_in_menu_has_legal_exact_score_gradient_and_family_charges(self):
        model=Route5VoxelEditor();obs=model.encoder.prepare_observation(self.x)
        menu=build_context_menu(self.h,self.context,self.support,.03,16,7)
        action,_=model.act(self.x,menu,torch.Generator().manual_seed(8),observation=obs)
        edited,ops=execute_plan(self.h.levels[0].coordinates,menu,action)
        self.assertEqual(sum(x['selected_voxel_charge']for x in ops['family_usage'].values()),ops['realized_charge'])
        self.assertEqual(len(torch.unique(edited,dim=0)),len(edited))
        stats=ActualCDLearner(model).update(action['log_probability'],-.2,.0001,'diagnostic')
        for role in ('encoder','policy'):
            self.assertGreater(stats['gradients'][role]['before_clip']['l2'],0)
            self.assertGreater(stats['gradients'][role]['update_L2'],0)

    def test_original_uniform_descriptors_and_seed_remain_unchanged(self):
        a=build_menu(self.h,.03,16,17,self.support);b=build_menu(self.h,.03,16,17,self.support)
        self.assertTrue(torch.equal(a.descriptors,b.descriptors))
        self.assertTrue((a.descriptors[:,14]==0).all())
        logits=torch.linspace(-1,1,len(a.costs));bl=torch.zeros(len(amount_choices(a.maximum_charge)))
        x=sample_legal_plan(bl,logits,a,torch.Generator().manual_seed(29))
        y=sample_legal_plan(bl,logits,b,torch.Generator().manual_seed(29))
        self.assertEqual(x['selected'],y['selected']);self.assertEqual(x['log_probability'],y['log_probability'])

    def test_context_mode_checkpoint_and_next_action_resume(self):
        model=Route5VoxelEditor();learner=ActualCDLearner(model);gen=torch.Generator().manual_seed(83)
        obs=model.encoder.prepare_observation(self.x);menu=build_context_menu(self.h,self.context,self.support,.03,16,7)
        action,_=model.act(self.x,menu,gen,observation=obs,amount_mode='multiscale')
        learner.update(action['log_probability'],-.1,.0001,'frame')
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'checkpoint.pth'
            save_checkpoint(path,model,learner,gen,{'menu_mode':'context-stratified','amount_mode':'multiscale','codec_sha256':{}},{})
            first,_=model.act(self.x,menu,gen,observation=obs,amount_mode='multiscale')
            other=Route5VoxelEditor();other_learner=ActualCDLearner(other);other_gen=torch.Generator()
            saved=restore_checkpoint(path,other,other_learner,other_gen)
            self.assertEqual(saved['config']['menu_mode'],'context-stratified')
            self.assertEqual(saved['config']['amount_mode'],'multiscale')
            second,_=other.act(self.x,menu,other_gen,observation=obs,amount_mode=saved['config']['amount_mode'])
            self.assertEqual(first['selected'],second['selected'])
            torch.testing.assert_close(first['log_probability'],second['log_probability'],rtol=0,atol=0)

    def test_multiscale_keeps_zero_and_restores_small_integer_budgets(self):
        fractional=amount_choices(1551);multi=amount_choices(1551,'multiscale')
        self.assertEqual(min(x for x in fractional if x),77)
        self.assertNotIn(32,fractional)
        self.assertTrue(all(x in multi for x in [0,1,2,4,8,16,32,64,128,256,512,1024,1551]))
        self.assertTrue(set(fractional).issubset(multi))
        model=Route5VoxelEditor();obs=model.encoder.prepare_observation(self.x)
        menu=build_context_menu(self.h,self.context,self.support,.03,16,7)
        action,_=model.act(self.x,menu,torch.Generator().manual_seed(4),observation=obs,amount_mode='multiscale')
        self.assertIn(action['requested_budget'],amount_choices(menu.maximum_charge,'multiscale'))
        edited,ops=execute_plan(self.h.levels[0].coordinates,menu,action)
        stats=ActualCDLearner(model).update(action['log_probability'],.2,.0001,'frame')
        self.assertTrue(np.isfinite(stats['gradient_pre_clip_L2']))


if __name__=='__main__':unittest.main()
