"""Condition coverage, isolation and matching evaluator parameter contracts."""
import argparse
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

from models.utils.training.compression_conditions import (
    SPARSE_CONDITIONS, select_training_condition, set_condition)


class ConditionsTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(sparsepcgc_native_bit_depth=10, _fixed_episode_steps=100)

    def test_each_fixed_frame_sees_all_six_conditions(self):
        args = self.args()
        for frame in range(100):
            seen = [select_training_condition(args, frame+100*episode) for episode in range(6)]
            self.assertEqual({(p['scale_ae'],p['scale_sr']) for p in seen},set(SPARSE_CONDITIONS))
        counts = Counter()
        for step in range(600):
            p = select_training_condition(args, step)
            counts[p['scale_ae'],p['scale_sr']] += 1
        self.assertEqual(set(counts.values()),{100})

    def test_dense_setting_and_coded_depth_match_each_request(self):
        args = self.args()
        for ae,sr in SPARSE_CONDITIONS:
            set_condition(args,dict(scale_ae=ae,scale_sr=sr))
            self.assertEqual(args.sparsepcgc_scale_m+ae+sr,10)
            self.assertEqual(args.sparsepcgc_dense_scale_ae_list,[ae])
            self.assertEqual(args.sparsepcgc_dense_scale_sr_list,[sr])
            self.assertEqual(args._autonomous_native_context_path,'')

    def test_main_and_experiment_share_autonomy_not_architecture(self):
        from models.utils.config.args import parse_pugan_args
        parsed=[]
        for switches in ([], ['--test_route','true'], ['--legacy_route','true']):
            with patch.object(sys,'argv',['train.py','--dataname','8i']+switches):
                parsed.append(parse_pugan_args(argparse.ArgumentParser(),'20261116','audit'))
        self.assertTrue(parsed[0].autonomous_route)
        self.assertFalse(parsed[0].multi_condition_training)
        self.assertTrue(parsed[1].autonomous_route)
        self.assertTrue(parsed[1].multi_condition_training)
        self.assertFalse(parsed[2].autonomous_route)
        self.assertEqual(parsed[0].test_route_amount_bins, parsed[1].test_route_amount_bins)

    def test_conditional_evaluation_uses_native_six_settings(self):
        import test_BDrate
        with patch.object(test_BDrate,'point_clouds',['/not/executed.ply']):
            args=test_BDrate.parse_args(['--conditioned-network'])
        self.assertEqual([(p['scale_ae'],p['scale_sr']) for p in args.points],list(SPARSE_CONDITIONS))
        self.assertTrue(all(p['voxel_size']==1. for p in args.points))


if __name__ == '__main__':
    unittest.main()
