"""CLI selection and Excel serialization; analytic fixtures are not measurements."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np

import test_BDrate
from utils.bdrate.report import summarize, write_report
from utils.bdrate.inputs import select_dataset_frames


class EvaluationSelectionTests(unittest.TestCase):
    def parse(self, options):
        return test_BDrate.parse_args(['--resolution', '1023'] + options)

    def assert_invalid(self, options):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse(options)

    def test_directory_is_sorted_and_is_the_actual_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('soldier/b.ply', 'loot/b.ply', 'loot/a.ply', 'loot/ignored.txt'):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            args = self.parse(['--input-dir', str(root), '--input-pattern', 'loot/*.ply',
                               '--max-clouds', '1', '--dataset', 'my_holdout',
                               '--network-dataset', '8i', '--model-date', '20261113',
                               '--model-time', '150727', '--model-name', '100', '--d1-only'])
            self.assertEqual(args.input, [str(root / 'loot/a.ply')])
            self.assertEqual((args.dataset, args.network_dataset), ('my_holdout', '8i'))
            self.assertEqual((args.model_date, args.model_time, args.model_name),
                             ('20261113', '150727', '100'))

    def test_normals_directory_matches_relative_gt_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, normals = Path(tmp) / 'gt', Path(tmp) / 'normals'
            (root / 'sequence').mkdir(parents=True)
            normals.mkdir()
            (root / 'sequence/frame.ply').touch()
            args = self.parse(['--input-dir', str(root), '--normals-dir', str(normals)])
            self.assertEqual(args.normals, [str(normals / 'sequence/frame.ply')])
            # Missing files are intentionally not invented; preflight will reject them.
            self.assertFalse(Path(args.normals[0]).exists())

    def test_directory_and_explicit_files_are_not_silently_combined(self):
        self.assert_invalid(['--input', '/not/executed.ply', '--input-dir', '/tmp'])

    def test_unmatched_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_invalid(['--input-dir', tmp])

    def test_directory_options_cannot_silently_change_explicit_file_selection(self):
        for options in (['--max-clouds', '1'], ['--normals-dir', '/tmp'],
                        ['--input-pattern', '*.ply']):
            self.assert_invalid(['--input', '/not/executed.ply'] + options)

    def test_bad_limits_and_path_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for options in (['--max-clouds', '0'], ['--input-pattern', '../*.ply']):
                self.assert_invalid(['--input-dir', tmp] + options)

    def test_aliases_do_not_evaluate_the_same_gt_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'gt.ply').touch()
            (root / 'alias.ply').symlink_to(root / 'gt.ply')
            self.assert_invalid(['--input-dir', str(root)])


class FilePresetTests(unittest.TestCase):
    def test_no_arguments_use_file_settings_and_select_each_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sequence in ('loot', 'soldier'):
                (root / sequence).mkdir()
                for index in range(3):
                    (root / sequence / ('frame%02d.ply' % index)).touch()
            with patch.multiple(test_BDrate, evaluation_root=str(root),
                                evaluation_sequences=None, evaluation_frame_indices=[1],
                                point_clouds=[], normals_files=[], d1_only=True,
                                geometry_resolution=1023, dataset_name='my_selected_frames'):
                args = test_BDrate.parse_args([])
            self.assertEqual(args.input, [str(root / seq / 'frame01.ply') for seq in ('loot', 'soldier')])
            self.assertEqual(args.input_selection['source'], 'file_dataset_preset')
            self.assertEqual(args.dataset, 'my_selected_frames')
            self.assertEqual(args.resolution, 1023)
            self.assertTrue(args.d1_only)

    def test_explicit_cli_input_does_not_inherit_file_preset_metric_mode(self):
        with patch.multiple(test_BDrate, evaluation_root='/must/not/be/accessed',
                            point_clouds=[], d1_only=True, geometry_resolution=1023):
            args = test_BDrate.parse_args(['--input', '/explicit/gt.ply', '--resolution', '511'])
        self.assertEqual(args.input, ['/explicit/gt.ply'])
        self.assertEqual(args.resolution, 511)
        self.assertFalse(args.d1_only)  # explicit CLI retains the existing D1+D2 default

    def test_d1_d2_flag_overrides_the_file_d1_only_preset(self):
        with patch.multiple(test_BDrate, point_clouds=['/configured/gt.ply'],
                            normals_files=[], d1_only=True):
            args = test_BDrate.parse_args(['--d1-d2', '--normals', '/configured/normals.ply'])
        self.assertFalse(args.d1_only)
        self.assertEqual(args.normals, ['/configured/normals.ply'])

    def test_explicit_directory_overrides_configured_file_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / 'frame.ply'
            gt.touch()
            with patch.object(test_BDrate, 'point_clouds', ['/old/configured/file.ply']):
                args = test_BDrate.parse_args(['--input-dir', tmp, '--resolution', '1023', '--d1-only'])
            self.assertEqual(args.input, [str(gt)])

    def test_frame_selection_never_substitutes_an_unavailable_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'sequence').mkdir()
            (root / 'sequence/a.ply').touch()
            with self.assertRaisesRegex(ValueError, 'out of range'):
                select_dataset_frames(root, [150])
            self.assertEqual(select_dataset_frames(root, None), [str(root / 'sequence/a.ply')])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                select_dataset_frames(root, [0, 0])


class ExcelExportTests(unittest.TestCase):
    def test_excel_keeps_rd_values_model_identity_status_and_bd_rate(self):
        from openpyxl import load_workbook
        rows = []
        quality = np.linspace(30., 45., 6)
        rates = 10 ** (quality / 20.)
        for series, scale in (('Baseline', 1.), ('MINE', .5)):
            for index in range(6):
                rows.append(dict(cloud='analytic_fixture.ply', dataset='analytic_fixture',
                    series=series, rate_index=index, parameters={'fixture': index}, status='ok',
                    original_points=1000, mine_points=999, decoded_points=998,
                    bits=float(rates[index]*scale*1000), bpp=float(rates[index]*scale),
                    d1_psnr=float(quality[index]), d2_psnr=float(quality[index]+1)))
        summary, diagnostics = summarize(rows, ['analytic_fixture.ply'], 6, list(range(6)))
        metadata = dict(model_date='20261113', model_time='150727', model_name='100',
                        dataset='analytic_fixture', mode='analytic_fixture_not_codec_evidence',
                        evaluation_status={'status': 'analytic_fixture'})
        with tempfile.TemporaryDirectory() as tmp:
            write_report(tmp, rows, summary, diagnostics, metadata)
            workbook = load_workbook(Path(tmp) / 'results.xlsx', read_only=True, data_only=True)
            self.assertEqual(workbook.sheetnames,
                             ['Run status', 'BD-rate', 'RD points', 'Sampling validation', 'Provenance',
                              'Rate changes', 'RD gap analysis'])
            measured_rows = list(workbook['RD points'].values)
            self.assertEqual(len(measured_rows), 13)
            first = dict(zip(measured_rows[0], measured_rows[1]))
            for field in ('original_points', 'mine_points', 'decoded_points', 'bits',
                          'bpp', 'd1_psnr', 'd2_psnr', 'parameters'):
                self.assertIn(field, first)
            self.assertAlmostEqual(first['bpp'], rows[0]['bpp'], places=13)
            exported = list(workbook['BD-rate'].values)
            for values in exported[1:]:
                result = dict(zip(exported[0], values))
                self.assertEqual(result['status'], 'ok')
                self.assertAlmostEqual(result['bd_rate_percent'], -50., places=10)
            provenance = dict(list(workbook['Provenance'].values)[1:])
            self.assertEqual(provenance['model_time'], '150727')
            self.assertEqual(provenance['model_date'], '20261113')
            workbook.close()
            with self.assertRaises(FileExistsError):
                write_report(tmp, rows, summary, diagnostics, metadata)


class InferenceContextTests(unittest.TestCase):
    def test_autonomous_route_reuses_the_training_context_builder(self):
        import torch
        from utils.bdrate.native_context import inference_voxel_context
        args = SimpleNamespace(compress='SparsePCGC', test_route=True,
                               heuristic_guidance_mode='ana_den6_online')
        points = torch.zeros(1, 6, 5)
        legacy = Mock(side_effect=AssertionError('legacy point keys cannot enter this route'))
        expected = {'global_voxel_coords': torch.ones(1, 3, 5)}
        with patch('models.utils.training.train_runtime._build_full_cloud_octree_context_for_train',
                   return_value=expected) as builder:
            self.assertIs(inference_voxel_context(points, args, legacy), expected)
            builder.assert_called_once()
            torch.testing.assert_close(builder.call_args[0][0], points[:, :3, :])
        legacy.assert_not_called()

    def test_other_routes_keep_the_existing_test_builder(self):
        import torch
        from utils.bdrate.native_context import inference_voxel_context
        for codec, experimental in [('SparsePCGC', False), ('G-PCC', False), ('OctAttention', False)]:
            args = SimpleNamespace(compress=codec, test_route=experimental,
                                   heuristic_guidance_mode='ana_den6_online')
            legacy = Mock(return_value=object())
            points = torch.zeros(1, 3, 5)
            self.assertIs(inference_voxel_context(points, args, legacy), legacy.return_value)
            legacy.assert_called_once_with(points, args)

    def test_native_observation_adapter_uses_gt_only_and_closes_its_worker(self):
        import torch
        from utils.bdrate.native_context import InferenceNativeContext
        args = SimpleNamespace()
        owner = InferenceNativeContext(args)
        encoder = Mock()
        encoder.encode_bits.return_value = {'bit': 128, 'point_count': 5}
        points = torch.arange(30).reshape(1, 6, 5).float()
        with patch('models.utils.loss.actual_encoder.build_actual_encoder', return_value=encoder) as build:
            result = owner._encode_actual_batch(args, points[:, :3, :])
            self.assertEqual(result['bit'], 128)
            torch.testing.assert_close(encoder.encode_bits.call_args[0][0], points[0, :3, :])
            owner._store_cached_actual_gt('gt', result)
            self.assertEqual(owner._get_cached_actual_gt('gt'), result)
            self.assertIs(owner._get_actual_encoder(args), encoder)
            build.assert_called_once()
        owner.close()
        encoder.close.assert_called_once()
        self.assertIsNone(owner.encoder)


if __name__ == '__main__':
    unittest.main()
