"""Summarize a saved RD run plus read-only native voxel-boundary tracing."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scipy.interpolate import Akima1DInterpolator
from utils.bdrate.curves import bd_rate, prepare_curve
from utils.bdrate.io import save_json, sha256
from utils.bdrate.rd_diagnostics import rate_differences, rd_gap_decomposition
from utils.bdrate.report import write_report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--previous-run', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    saved = json.loads((options.run/'summary.json').read_text())
    metadata = copy.deepcopy(saved['metadata'])
    rows = [json.loads(line) for line in (options.run/'rd_points.jsonl').read_text().splitlines()]
    traces = json.loads(options.trace.read_text())
    trace_by_key = {(r['cloud'], r['rate_index']): r for r in traces}
    differences = rate_differences(rows)
    decomposition = rd_gap_decomposition(rows)
    by_voxel = []
    for index in sorted({r['rate_index'] for r in rows}):
        group = [r for r in differences if r['rate_index']==index]
        native = [trace_by_key[r['cloud'],index] for r in group]
        by_voxel.append(dict(
            rate_index=index, voxel_size=group[0]['parameters']['voxel_size'], clouds=len(group),
            rate_change_percent_mean=statistics.mean(r['same_setting_rate_change_percent'] for r in group),
            d1_psnr_change_db_mean=statistics.mean(r['d1_psnr_change_db'] for r in group),
            input_voxel_set_difference_mean=statistics.mean(r['codec_input']['symmetric_difference'] for r in native),
            coded_voxel_set_difference_mean=statistics.mean(r['coded_occupancy']['symmetric_difference'] for r in native),
            identical_coded_voxel_sets=sum(r['coded_occupancy']['identical'] for r in native)))
    interpolation, parity = [], []
    for index, cloud in enumerate(metadata['config']['input']):
        paired = {series: sorted([r for r in rows if r['cloud']==cloud and r['series']==series],
                                 key=lambda r:r['rate_index']) for series in ('Baseline','MINE')}
        b,m = paired['Baseline'],paired['MINE']
        arguments = ([r['bpp'] for r in b],[r['d1_psnr'] for r in b],
                     [r['bpp'] for r in m],[r['d1_psnr'] for r in m])
        x,y,_ = prepare_curve(arguments[0],arguments[1])
        baseline = Akima1DInterpolator(x,y)
        q = m[0]['d1_psnr']
        interpolation.append(dict(cloud=cloud,
            akima_bd_percent=bd_rate(*arguments)['bd_rate_percent'],
            pchip_bd_percent=bd_rate(*arguments,method='pchip')['bd_rate_percent'],
            training_point_mine_psnr=q,
            training_point_equal_quality_rate_change_percent=100.*(m[0]['bpp']/10.**float(baseline(q))-1.),
            equal_quality_rate_note='Baseline Akima interpolation at measured MINE PSNR, not a new encode'))
        if options.previous_run:
            relative=Path('cloud_%04d'%index)/'network/mine/0000_Mine.ply'
            parity.append(dict(cloud=cloud,mine_bytes_identical_to_previous_run=
                               sha256(options.run/relative)==sha256(options.previous_run/relative)))
    metadata.update(report_mode='read-only reanalysis of existing 48 RD measurements plus native load/downscale tracing',
                    original_measurement_run=str(options.run), native_trace=str(options.trace),
                    new_network_training_steps=0, new_codec_encodes=0, new_psnr_measurements=0)
    write_report(options.output,rows,saved['summary'],saved['sampling'],metadata,
                 additional_sheets=(('By voxel size',by_voxel),('Native occupancy trace',traces),
                                    ('Interpolation check',interpolation),('MINE parity',parity)))
    details=dict(by_voxel=by_voxel,per_rate=differences,decomposition=decomposition,
                 native_trace=traces,interpolation=interpolation,mine_parity=parity)
    save_json(options.output/'analysis.json',details)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    v=[r['voxel_size'] for r in by_voxel]
    for ax,key,label in zip(axes,['rate_change_percent_mean','d1_psnr_change_db_mean','coded_voxel_set_difference_mean'],
                           ['Actual bits change [%]','D1 PSNR change [dB]','Changed coded occupancy voxels']):
        ax.plot(v,[r[key] for r in by_voxel],marker='o');ax.axhline(0,color='gray',lw=.7)
        ax.set(xlabel='Codec voxel_size (AE=0, SR=2)',ylabel=label);ax.grid(True,alpha=.3)
    fig.tight_layout();fig.savefig(options.output/'voxel_size_effect.png',dpi=160);plt.close(fig)
    print('Analysis Excel:',options.output/'results.xlsx')
    for record in by_voxel:print(record)


if __name__=='__main__':
    main()
