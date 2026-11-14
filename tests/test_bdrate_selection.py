"""CLI selection and Excel serialization; analytic fixtures are not measurements."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import test_BDrate
from utils.bdrate.report import summarize, write_report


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
                             ['Run status', 'BD-rate', 'RD points', 'Sampling validation', 'Provenance'])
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


if __name__ == '__main__':
    unittest.main()
