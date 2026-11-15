"""Fixed AE/SR RD sweep and the existing native-parser depth contract."""
import argparse
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import test_BDrate
from utils.bdrate.codecs import default_points, validate_points
from utils.bdrate.rd_settings import fixed_sparsepcgc_points, sparsepcgc_network_switches


class FixedScaleTests(unittest.TestCase):
    def parse(self, options):
        # CLI construction must not depend on the workstation's dataset files.
        with patch.object(test_BDrate, 'point_clouds', ['/not/executed.ply']):
            return test_BDrate.parse_args(options)

    def test_default_entry_uses_trained_ae_sr_and_six_voxel_sizes(self):
        args = self.parse([])
        self.assertEqual(args.rd_point_source, 'fixed_ae_sr_codec_voxel_size_sweep')
        self.assertEqual(len(args.points), 6)
        self.assertTrue(all(point['scale_ae']==0 and point['scale_sr']==2 for point in args.points))
        self.assertEqual([point['voxel_size'] for point in args.points],
                         [1., 1.25, 1.5, 2., 3., 4.])
        self.assertIn('--sparsepcgc_scale_sr', args.network_extra_args)
        self.assertEqual(args.network_extra_args[args.network_extra_args.index('--sparsepcgc_scale_sr')+1], '2')

    def test_cli_can_override_ae_sr_and_quantizers(self):
        args = self.parse(['--sp-scale-ae', '1', '--sp-scale-sr', '1',
                                      '--sp-voxel-sizes', '1', '2', '3', '4'])
        self.assertEqual(args.points, fixed_sparsepcgc_points(1, 1, [1., 2., 3., 4.]))
        validate_points('SparsePCGC', args.points)

    def test_derived_m_matches_original_parser(self):
        from models.utils.config.args import parse_pugan_args
        for ae, sr in [(0, 2), (0, 1), (1, 2)]:
            options = ['test.py', '--compression', 'SparsePCGC', '--dataname', '8i',
                       '--test_route', 'true'] + sparsepcgc_network_switches(ae, sr, 10)
            parser = argparse.ArgumentParser()
            parser.add_argument('--trainORtest', default='test')
            with patch.object(sys, 'argv', options):
                parsed = parse_pugan_args(parser, '20261115', 'test')
            self.assertEqual(parsed.sparsepcgc_scale_ae, ae)
            self.assertEqual(parsed.sparsepcgc_scale_sr, sr)
            self.assertEqual(parsed.sparsepcgc_scale_m+ae+sr, 10)

    def test_other_codec_default_points_are_unchanged(self):
        args = self.parse(['--codec', 'G-PCC'])
        self.assertEqual(args.points, default_points('G-PCC'))

    def test_no_one_point_or_duplicate_fake_bd_curve(self):
        for sizes in [[1.], [1., 1., 1., 1.]]:
            with self.assertRaises(ValueError):
                validate_points('SparsePCGC', fixed_sparsepcgc_points(0, 2, sizes))

    def test_inconsistent_native_depth_and_duplicate_forwarded_flags_are_rejected(self):
        with self.assertRaises(ValueError):
            sparsepcgc_network_switches(1, 10, 10)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse(['--', '--sparsepcgc_scale_sr', '1'])


if __name__ == '__main__':
    unittest.main()
