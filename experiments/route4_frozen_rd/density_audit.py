"""Nine-point sensitivity check of ALREADY FIXED policies; no further selection.

The extra voxel sizes were registered before Test. This post-measurement audit
only densifies all retained policies equally, never tunes their settings.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.route4_frozen_rd.runner import Study, TEST, VOXELS
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.curves import bd_rate
from utils.bdrate.io import save_json
import openpyxl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    while not (a.root / 'final_results.json').exists():
        time.sleep(10)
    study = Study(a.root, 'density_sensitivity')
    folder = a.root / 'density_sensitivity'
    folder.mkdir()
    selection = json.loads((a.root / 'selection.json').read_text())
    profiles = dict(combined=selection['methods']['combined'],
                    fixed_prune_only=dict(phase=[0, 0, 0], strength=1., families=['Prune'], checkpoint='42'))
    save_json(folder / 'protocol.json', dict(
        role='Sampling sensitivity only; no new policy selection',
        voxels=sorted(set(VOXELS + [1.75, 2.25, 2.5])), fixed_profiles=profiles,
        after_primary_Test=True, knots='All pre-registered additional voxel sizes, no dropping points'))
    outcomes = []
    results = []
    try:
        for gt in TEST:
            base = [study.measure(gt, v, baseline=True, label='density_baseline')
                    for v in sorted(set(VOXELS + [1.75, 2.25, 2.5]))]
            for name, cfg in profiles.items():
                mine = [study.measure(gt, r['voxel_size'], tuple(cfg['phase']), cfg['strength'],
                                      tuple(cfg['families']), cfg['checkpoint'], label='density_' + name)
                        for r in base]
                base6 = [r for r in base if r['voxel_size'] in VOXELS]
                mine6 = [r for r in mine if r['voxel_size'] in VOXELS]
                outcomes.append(dict(gt=gt, method=name, baseline=base, mine=mine, fair=curve_results(base, mine)))
                for metric in ('d1', 'd2'):
                    for interp in ('akima', 'pchip'):
                        values = []
                        for b, m in ((base6, mine6), (base, mine)):
                            values.append(bd_rate([r['bpp'] for r in b], [r[metric + '_psnr'] for r in b],
                                                  [r['bpp'] for r in m], [r[metric + '_psnr'] for r in m],
                                                  method=interp))
                        results.append(dict(gt=gt, method=name, metric=metric, interpolation=interp,
                                            six=values[0], nine=values[1],
                                            nine_minus_six_percentage_points=(values[1]['bd_rate_percent'] - values[0]['bd_rate_percent'])
                                            if all(v['status'] == 'ok' for v in values) else None))
        means = []
        for name in profiles:
            for metric in ('d1', 'd2'):
                for interp in ('akima', 'pchip'):
                    selected = [r for r in results if (r['method'], r['metric'], r['interpolation']) == (name, metric, interp)]
                    row = dict(method=name, metric=metric, interpolation=interp)
                    for count in ('six', 'nine'):
                        vals = [r[count]['bd_rate_percent'] for r in selected if r[count]['status'] == 'ok']
                        row[count] = statistics.mean(vals) if len(vals) == 4 else None
                    means.append(row)
        save_json(folder / 'outcomes.json', outcomes)
        save_json(folder / 'summary.json', dict(averages=means, per_cloud=results))
        w = openpyxl.Workbook(); s = w.active; s.title = 'Density sensitivity'
        s.append(['method', 'metric', 'interpolation', 'six', 'nine'])
        for r in means:
            s.append([r[k] for k in ('method', 'metric', 'interpolation', 'six', 'nine')])
        s = w.create_sheet('All actual RD points')
        keys = ['cloud', 'method', 'series', 'voxel_size', 'bits', 'bpp', 'd1_psnr', 'd2_psnr', 'file']
        s.append(keys)
        for case in outcomes:
            for series in ('baseline', 'mine'):
                for r in case[series]:
                    row = dict(r, cloud=case['gt'], method=case['method'], series=series)
                    s.append([row.get(k) for k in keys])
        w.save(folder / 'results.xlsx')
        print('DENSITY_SENSITIVITY', json.dumps(means), flush=True)
        save_json(a.root / 'density_sensitivity_completed.json', dict(completed=True, policy_changed=False))
    finally:
        study.close()


if __name__ == '__main__':
    main()
