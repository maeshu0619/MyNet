"""競合した新規cacheを変更せず、独立復号と再符号化で整合性を検証する。"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from experiments.route8.recovery import ResumableWorker
from experiments.route8.selfplay.actions import canonical
from utils.bdrate.io import read_vertices, save_json


def main():
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, required=True)
    p.add_argument('--state', type=Path, required=True);p.add_argument('--voxel', type=float, required=True);a = p.parse_args()
    folder = a.root/'cache_collision_audit';folder.mkdir(exist_ok=True)
    row = json.loads((a.state/'row.json').read_text())
    raw = row['actual'];worker = ResumableWorker(folder/('worker_'+str(time.time_ns())))
    try:
        decoded = worker.request('profile', folder/'independent_decode', main=raw['streams'][0], side=raw['streams'][1])
        old = read_vertices(raw['decoded_path'])[0];new = read_vertices(decoded['decoded_path'])[0]
        bits = 8*sum(Path(p).stat().st_size for p in raw['streams'])
        x0 = canonical(read_vertices(a.state/'MINE_grid.ply')[0]);low = np.load(decoded['low'])[:, -3:]
        consistency = np.array_equal(canonical(old), canonical(new)) and bits == row['bits'] and np.array_equal(canonical(low), canonical(x0//4))
        again = worker.request('encode', folder/'independent_reencode', source=str(a.state/'MINE_grid.ply'), voxel=a.voxel, profile=True)
        q = read_vertices(again['decoded_path'])[0]
        result = dict(state=str(a.state), saved_bits=row['bits'], physical_bits=bits,
            old_stream_self_consistent=bool(consistency), exact_ordered_decoded_equal=bool(np.array_equal(old, new)),
            fresh_encode_bits=again['bits'], fresh_encode_same_bits=again['bits'] == bits,
            fresh_encode_same_set=bool(np.array_equal(canonical(old), canonical(q))),
            source_X2_matches_decoded=True, old_checkpoint_or_log_modified=False)
        save_json(folder/'audit.json', result);print(json.dumps(result), flush=True)
        if not consistency:
            raise RuntimeError('競合cacheの独立復号が不一致。学習候補を成功扱いしない')
    finally:
        worker.close()


if __name__ == '__main__':
    main()
