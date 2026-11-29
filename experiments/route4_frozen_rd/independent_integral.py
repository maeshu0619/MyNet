"""Independently integrate saved final curves without the repository BD helper."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator
from scipy.integrate import quad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    out = Path(json.loads((a.root / 'final_results.json').read_text())['report_directory'])
    cases = json.loads((a.root / 'test_outcomes.json').read_text())
    for name in ('rd_pool_oracle/outcomes.json', 'fixed_prune_control/outcomes.json'):
        if (a.root / name).exists():
            cases += json.loads((a.root / name).read_text())
    results = []
    for case in cases:
        for metric in ('d1', 'd2'):
            for method, cls in (('akima', Akima1DInterpolator), ('pchip', PchipInterpolator)):
                saved = case['fair'][metric][method]
                if saved['status'] != 'ok':
                    results.append(dict(method=case['method'], gt=case['gt'], metric=metric,
                                        interpolation=method, invalid_reason=saved.get('error')))
                    continue
                curves = []
                intervals = []
                for kind in ('baseline', 'mine'):
                    ordered = sorted(case[kind], key=lambda r: r[metric + '_psnr'])
                    q = np.array([r[metric + '_psnr'] for r in ordered])
                    y = np.log10([r['bits'] for r in ordered])
                    if np.any(np.diff(q) <= 0) or np.any(np.diff(y) <= 0):
                        raise RuntimeError('Saved valid curve is not strictly monotonic')
                    curves.append(cls(q, y))
                    intervals.append((q[0], q[-1]))
                low = max(t[0] for t in intervals)
                high = min(t[1] for t in intervals)
                knots = sorted({float(x) for f in curves for x in f.x if low < x < high})
                integral, error = quad(lambda q: float(curves[1](q) - curves[0](q)),
                                       low, high, points=knots, epsabs=1e-11)
                result = 100 * math.expm1(math.log(10) * integral / (high - low))
                difference = result - saved['bd_rate_percent']
                results.append(dict(method=case['method'], gt=case['gt'], metric=metric,
                                    interpolation=method, PSNR_low=low, PSNR_high=high,
                                    independent_BD=result, saved_BD=saved['bd_rate_percent'],
                                    difference=difference, quad_absolute_error=error))
                if abs(difference) > 1e-8:
                    raise RuntimeError('Independent BD integration mismatch: ' + str(results[-1]))
    with (out / 'independent_integral.json').open('x') as f:
        json.dump(dict(results=results, all_valid_differences_below_1e_minus8=True), f, indent=2)
    print('Independent integral verified', sum('difference' in r for r in results), 'curves')


if __name__ == '__main__':
    main()
