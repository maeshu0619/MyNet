"""Zero-shot Native-context RD experiment; never changes weights or training.

Only AE=0/SR settings supported by the existing native observer are tested.
Baseline measurements are reused only with the exact same GT and model hashes.
New MINE clouds are actually encoded, decoded and compared to Original GT.
This is an inference experiment, not evidence of multi-rate training success.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.bdrate.codecs import encode_decode
from utils.bdrate.io import read_vertices, save_json, sha256
from utils.bdrate.metrics import evaluate
from utils.bdrate.runner import _network_output


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cloud-index', type=int, default=0)
    parser.add_argument('--sr', type=int, nargs='+', default=[1, 3])
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((options.run/'summary.json').read_text())['metadata']
    rows = [json.loads(line) for line in (options.run/'rd_points.jsonl').read_text().splitlines()]
    clouds = sorted({row['cloud'] for row in rows})
    gt = Path(clouds[options.cloud_index])
    inference_args = json.loads((options.run/('cloud_%04d'%options.cloud_index)/
                                'network/effective_args.json').read_text())
    native_depth = int(inference_args['sparsepcgc_native_bit_depth'])
    checkpoint = metadata['checkpoint']
    if sha256(checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('Checkpoint changed since measured reference run')
    results = []
    for sr in options.sr:
        if not 0 <= sr < native_depth:
            raise ValueError('SR must leave at least one native coded level')
        selected = {row['series']: row for row in rows if row['cloud'] == str(gt)
                    and row['parameters'] == {'scale_ae': 0, 'scale_sr': sr}}
        if set(selected) != {'Baseline', 'MINE'} or any(row['status'] != 'ok' for row in selected.values()):
            raise ValueError('No complete exact reference setting')
        baseline, previous = selected['Baseline'], selected['MINE']
        if baseline['source_sha256'] != sha256(gt):
            raise ValueError('Original GT changed')
        folder = options.output/('sr_%d'%sr)
        folder.mkdir()
        args = SimpleNamespace(**metadata['config'])
        args.network_extra_args = list(args.network_extra_args) + [
            '--sparsepcgc_scale_sr', str(sr), '--sparsepcgc_dense_scale_sr_list', str(sr),
            '--sparsepcgc_scale_m', str(native_depth-sr)]
        print('[START] SR={}, unchanged checkpoint={}, GT={}'.format(sr, checkpoint, gt), flush=True)
        mine = _network_output(args, gt, folder/'network', checkpoint)
        dest = folder/'codec'
        dest.mkdir()
        measured = encode_decode('SparsePCGC', mine, dest,
                                 {'scale_ae': 0, 'scale_sr': sr}, vars(args))
        measured.update(evaluate(gt, measured['decoded_path'], dest, args.pc_error,
                                 args.resolution, require_d2=False, timeout=args.timeout))
        with (folder/'network/profile.csv').open() as stream:
            profile = next(csv.DictReader(stream))
        result = dict(gt=str(gt), model_sha256=sha256(checkpoint), sr=sr,
                      experiment='zero-shot native context matches RD SR; no training or oracle selection',
                      baseline_bits=baseline['bits'], baseline_d1=baseline['d1_psnr'],
                      previous_bits=previous['bits'], previous_d1=previous['d1_psnr'],
                      conditioned_bits=measured['bits'], conditioned_d1=measured['d1_psnr'],
                      previous_rate_percent=100.*(previous['bits']/baseline['bits']-1.),
                      conditioned_rate_percent=100.*(measured['bits']/baseline['bits']-1.),
                      previous_psnr_change_db=previous['d1_psnr']-baseline['d1_psnr'],
                      conditioned_psnr_change_db=measured['d1_psnr']-baseline['d1_psnr'],
                      counts={name: int(profile[name]) for name in ('add_points','delete_points','adjust_points')},
                      original_points=baseline['original_points'], mine_points=len(read_vertices(mine)[0]),
                      measurement=measured)
        save_json(folder/'result.json', result)
        results.append(result)
        print('[DONE]', json.dumps({k:v for k,v in result.items() if k!='measurement'}), flush=True)
    if sha256(checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('Checkpoint changed during experiment')
    save_json(options.output/'summary.json', dict(results=results, limitations=[
        'Only one frame unless repeated explicitly; no new full BD curve measured',
        'No AE=1 native probability observation is invented',
        'Different-context input is zero-shot for these fixed weights']))


if __name__ == '__main__':
    main()
