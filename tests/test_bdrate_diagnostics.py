"""Analytic diagnostics checks; no values here are codec measurements."""
import math
import unittest

from utils.bdrate.rd_diagnostics import rate_differences, rd_gap_decomposition


def fixture(quality_shift=-.5, rate_scale=.95):
    rows = []
    for series in ('Baseline', 'MINE'):
        for index in range(6):
            q = 30.+index*2.
            bpp = 10.**(q/20.)
            rows.append(dict(cloud='analytic', rate_index=index, series=series, status='ok',
                             parameters={'fixture_index': index}, original_points=1000,
                             bits=1000*bpp*(rate_scale if series=='MINE' else 1.),
                             bpp=bpp*(rate_scale if series=='MINE' else 1.),
                             d1_psnr=q+(quality_shift if series=='MINE' else 0.)))
    return rows


class RDGapTests(unittest.TestCase):
    def test_sub_db_shift_is_not_rounded_to_equal_quality(self):
        row = rate_differences(fixture())[0]
        self.assertAlmostEqual(row['same_setting_rate_change_percent'], -5.)
        self.assertEqual(row['d1_psnr_change_db'], -.5)
        self.assertAlmostEqual(row['d1_mse_ratio_from_psnr'], 10.**.05)
        gap = rd_gap_decomposition(fixture())[0]
        self.assertAlmostEqual(gap['actual_bd_rate_percent'], (.95*10.**.025-1.)*100.)
        self.assertGreater(gap['actual_bd_rate_percent'], 0.)

    def test_exact_log_decomposition_uses_one_overlap_interval(self):
        gap = rd_gap_decomposition(fixture())[0]
        actual = 1.+gap['actual_bd_rate_percent']/100.
        product = (1.+gap['rate_only_counterfactual_percent']/100.)*(1.+gap['quality_shift_component_percent']/100.)
        self.assertAlmostEqual(actual, product, places=13)
        self.assertAlmostEqual(gap['log10_additivity_error'], 0., places=13)
        self.assertAlmostEqual(gap['rate_only_counterfactual_percent'], -5.)

    def test_five_percent_saving_everywhere_at_equal_quality_gives_minus_five_bd(self):
        gap = rd_gap_decomposition(fixture(quality_shift=0.))[0]
        self.assertAlmostEqual(gap['actual_bd_rate_percent'], -5., places=11)
        self.assertAlmostEqual(gap['quality_shift_component_percent'], 0., places=11)

    def test_mismatched_settings_are_not_compared(self):
        rows = fixture()
        rows[-1]['parameters'] = {'different': True}
        with self.assertRaises(ValueError):
            rate_differences(rows)
        self.assertEqual(rd_gap_decomposition(rows), [])


if __name__ == '__main__':
    unittest.main()
