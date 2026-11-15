"""Reanalyse existing RD measurements and optionally measure raw MINE geometry.

Original logs/streams/checkpoints are read-only. All reports/pc_error outputs go
to a new directory. Counterfactual decomposition is explicitly not a measurement.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.bdrate.rd_diagnostics import rate_differences, rd_gap_decomposition
from utils.bdrate.io import save_json, sha256
from utils.bdrate.metrics import evaluate
from utils.bdrate.report import write_report
from utils.bdrate.curves import bd_rate


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--training-csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--measure-precodec-quality', action='store_true')
    parser.add_argument('--reuse-raw-quality', type=Path, help='Previously measured gap_details.json; hashes are checked')
    parser.add_argument('--context-probe', type=Path, help='Optional completed context-probe summary.json')
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    saved = json.loads((options.run/'summary.json').read_text())
    metadata = copy.deepcopy(saved['metadata'])
    config = metadata['config']
    rows = [json.loads(line) for line in (options.run/'rd_points.jsonl').read_text().splitlines()]
    with options.training_csv.open() as stream:
        train = list(csv.DictReader(stream))
    columns = ['episode', 'fresh_actual_delta', 'full_cloud_val_actual_percent', 'geom_loss',
               'added_ratio_percent', 'deleted_ratio_percent', 'adjusted_ratio_percent',
               'checkpoint_eligible', 'checkpoint_ineligible_reason']
    training_tail = [{key: row.get(key) for key in columns} for row in train[-5:]]
    operations, raw_quality = [], []
    if options.reuse_raw_quality:
        raw_quality = json.loads(options.reuse_raw_quality.read_text())['raw_quality']
        for measured in raw_quality:
            if (sha256(measured['cloud']) != measured['gt_sha256'] or
                    sha256(measured['mine_path']) != measured['mine_sha256']):
                raise ValueError('Raw quality source changed')
    for index, cloud in enumerate(config['input']):
        folder = options.run/('cloud_%04d'%index)/'network'
        with (folder/'profile.csv').open() as stream:
            profile = next(csv.DictReader(stream))
        operations.append(dict(cloud=cloud, **{key: float(profile[key])*100.
            for key in ('add_ratio', 'delete_ratio', 'adjust_ratio')}))
        if options.measure_precodec_quality and not options.reuse_raw_quality:
            destination = options.output/('raw_quality_%04d'%index)
            destination.mkdir()
            gt, mine = Path(cloud), Path(profile['output_path'])
            print('[MEASURE] Original GT vs pre-codec MINE:', gt.name, flush=True)
            measured = evaluate(gt, mine, destination, config['pc_error'],
                                config['resolution'], require_d2=False, timeout=config['timeout'])
            raw_quality.append(dict(cloud=cloud, mine_path=str(mine),
                gt_sha256=sha256(gt), mine_sha256=sha256(mine), **measured))
    differences = rate_differences(rows)
    decomposition = rd_gap_decomposition(rows)
    trials, variant_curves = [], []
    if options.context_probe:
        trials = json.loads(options.context_probe.read_text())['results']
        if any(trial['model_sha256'] != metadata['checkpoint_sha256'] for trial in trials):
            raise ValueError('Context experiment used another checkpoint')
        cloud = trials[0]['gt']
        paired = {series: sorted([row for row in rows if row['cloud']==cloud and row['series']==series],
                                 key=lambda row:row['rate_index']) for series in ('Baseline','MINE')}
        for chosen in ([1], [1, 3]):
            mine_rates = [row['bpp'] for row in paired['MINE']]
            mine_quality = [row['d1_psnr'] for row in paired['MINE']]
            for trial in trials:
                if trial['sr'] in chosen:
                    index = next(i for i,row in enumerate(paired['MINE'])
                                 if row['parameters']=={'scale_ae':0,'scale_sr':trial['sr']})
                    mine_rates[index] = trial['conditioned_bits']/paired['Baseline'][index]['original_points']
                    mine_quality[index] = trial['conditioned_d1']
            result = bd_rate([row['bpp'] for row in paired['Baseline']],
                             [row['d1_psnr'] for row in paired['Baseline']],mine_rates,mine_quality)
            variant_curves.append(dict(cloud=cloud, changed_native_sr=chosen,
                scope='six actual measured knots assembled from runs; posthoc one-frame inference variant, not independent validation',**result))
    metadata.update(report_mode='reanalysis of saved measurements, not a new RD run',
                    measurement_run=str(options.run), training_csv=str(options.training_csv),
                    training_csv_sha256=sha256(options.training_csv),
                    diagnostic_interpretation='counterfactual curves are analytic explanations, not achievable measured codecs')
    write_report(options.output, rows, saved['summary'], saved['sampling'], metadata,
                 additional_sheets=(('Training reference', training_tail),
                                    ('Operation percentages', operations),
                                    ('Precodec quality', raw_quality),
                                    ('Context trials', [{k:v for k,v in row.items() if k!='measurement'} for row in trials]),
                                    ('Context curve variants', variant_curves)))
    details = dict(training_tail=training_tail, operations_percent=operations,
                   differences=differences, decomposition=decomposition, raw_quality=raw_quality,
                   context_trials=trials, context_curve_variants=variant_curves)
    save_json(options.output/'gap_details.json', details)
    print('Analysis Excel:', options.output/'results.xlsx', flush=True)
    for record in decomposition:
        print(Path(record['cloud']).name, record, flush=True)


if __name__ == '__main__':
    main()
