"""Guard against converting absent/invalid observations into apparent progress."""
import unittest
from .progress_audit import completed_blocks, matched_rows


class ProgressAuditTests(unittest.TestCase):
    def test_incomplete_sweep_is_not_imputed(self):
        rows = [dict(curve=i + 1, training_step=9 * (i + 1), series=str(i % 3),
                     valid=True, j_bd=-i) for i in range(8)]
        blocks = completed_blocks(rows, 3)
        self.assertEqual([r['training_step'] for r in blocks], [27, 54])
        self.assertEqual([r['mean_j_bd'] for r in blocks], [-1., -4.])

    def test_invalid_value_does_not_become_a_sweep(self):
        rows = [dict(curve=i + 1, training_step=9 * (i + 1), series=str(i),
                     valid=True, j_bd=-i) for i in range(3)]
        rows[1]['valid'] = False
        self.assertEqual(completed_blocks(rows, 3), [])

    def test_mismatched_noise_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'temperature'):
            matched_rows(dict(temperature=1), [], dict(temperature=1.35, learn='none'), [])

    def test_invalid_pair_has_no_synthetic_delta(self):
        row = dict(curve=1, training_step=9, series='loot', valid=False, j_bd=None)
        pairs = matched_rows({}, [row], dict(learn='none'), [dict(row, valid=True, j_bd=-4.)])
        self.assertIsNone(pairs[0]['delta_pp'])
        self.assertFalse(pairs[0]['valid_pair'])


if __name__ == '__main__':
    unittest.main()
