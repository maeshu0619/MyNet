"""保存Prune streamを出発点に、SR点数と実復号品質の関係を調べる独立実験。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from utils.bdrate.io import read_vertices, save_json, sha256
from utils.bdrate.metrics import evaluate
from experiments.native_rd_search.worker import Worker
from experiments.route6_diagnosis.analyze import matched

PREV = Path('/data/maejima/log/independent_experiments/route6_final_20261203_18updates_checked')
PRUNE = Path('/data/maejima/log/independent_experiments/route6_diagnosis_20261204_013046_8bac72')
METRIC = '/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'
_QUALITY_CANONICAL = {}


def load(p): return json.loads(Path(p).read_text())


def header(side):
    raw = Path(side).read_bytes(); fmt = '<8sBId3dIQ'; size = struct.calcsize(fmt)
    values = struct.unpack(fmt, raw[:size])
    if values[0] != b'MYSP0001' or values[1:3] != (0, 2): raise ValueError('AE0/SR2以外')
    return dict(voxel=values[3], origin=list(values[4:7]),
        counts=np.frombuffer(raw[size:size+16], dtype='<u8').astype(int).tolist())


def quality(gtfolder, path, folder):
    if (folder/'pc_error.stdout.txt').exists():
        from utils.bdrate.metrics import parse_pc_error
        return parse_pc_error((folder/'pc_error.stdout.txt').read_text())
    folder.mkdir(parents=True, exist_ok=False)
    key=str(gtfolder.resolve())
    if key not in _QUALITY_CANONICAL:
        result=evaluate(gtfolder/'GT.ply', path, folder, METRIC, 1023., str(gtfolder/'normals.ply'))
        _QUALITY_CANONICAL[key]=(load(folder/'pc_error.command.json'),result)
        return result
    # 最初に既存evaluateが検証・変換した同じGT/float32法線を再利用する。演算・引数は変更しない。
    from utils.bdrate.io import run_command
    from utils.bdrate.metrics import parse_pc_error
    original,metadata=_QUALITY_CANONICAL[key]
    command=[('--fileB='+str(path))if x.startswith('--fileB=')else x for x in original]
    run_command(command,folder,'pc_error',3600)
    output=(folder/'pc_error.stdout.txt').read_text();result=dict(metadata,**parse_pc_error(output))
    warnings=[line.strip()for line in output.splitlines()if 'warning'in line.lower()]
    if any('requested neighbors could not be found'in line.lower()for line in warnings):raise ValueError('MPEG近傍不足')
    result['metric_warnings']=warnings
    return result


def score(base, row):
    values = {m:matched(base, row, m, 'pchip') for m in ('d1', 'd2')}
    if any(values[m]['rate_percent'] is None for m in values): return None, values
    return max(values[m]['rate_percent'] for m in values), values


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'protocol.json', dict(created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        hypothesis='固定ordered X2でNative SR top-k点数を方向別品質に適合。小幅count変更を無根拠に良いとはしない。',
        phase='Validationのみ。独立Testの設計選択には使用しない。',
        N0_ratios=[1., .98, 1.02, .95, 1.05], N1_ratios=[1., .98, 1.02],
        source_checkpoint='20261104/174041/42.pth', base='保存済み同条件Prune100',
        rate_note='SR直接候補のbitsは保存streamを参照。合法X0実現と再符号化前は新規Actual成果と呼ばない。',
        rounds_max=3, finish_deadline_JST='2026-12-04T23:59:59+09:00',
        allocation='代表3条件で仮説比較→有望方式だけValidation全9点→規則固定→未使用Test全9点。最終評価4時間を確保。'))
    cases = load(PREV/'validation_final.json')['results']; rows = []
    worker = Worker(out/'worker')
    try:
        for case in cases:
            cloud = Path(case['source']).stem; gtfolder = PREV/'frames'/cloud
            for voxel in (1.5, 2., 3.):
                f = out/cloud/str(voxel); f.mkdir(parents=True)
                old = load(PRUNE/'validation'/cloud/str(voxel)/'row.json')
                native = old['actual']; h = header(native['streams'][1]); n0, n1 = h['counts']
                profile = worker.request('profile', f/'profile', main=native['streams'][0], side=native['streams'][1])
                a = np.unique(read_vertices(profile['decoded_path'])[0], axis=0)
                b = np.unique(read_vertices(native['decoded_path'])[0], axis=0)
                if not np.array_equal(a, b): raise RuntimeError('保存stream独立復号の座標集合不一致')
                for r1 in (1., .98, 1.02):
                    target1 = round(n1*r1); targets0 = list(dict.fromkeys(round(n0*r) for r in (1., .98, 1.02, .95, 1.05)))
                    sr = worker.request('sr_grid', f/('n1_'+str(target1)), low=profile['low'], n1=target1,
                        n0s=targets0, voxel=voxel, origin=h['origin'])
                    for candidate in sr['rows']:
                        started = time.perf_counter()
                        metric = quality(gtfolder, candidate['decoded_path'], f/('metric_%d_%d' % (candidate['n0'],target1)))
                        row = dict(cloud=cloud, voxel_size=voxel, n0=candidate['n0'], n1=target1,
                            ratio0=candidate['n0']/n0, ratio1=target1/n1, bits=native['bits'],
                            quality_source='Native SR直接top-k（entropy再符号化未実施）',
                            decoded_path=candidate['decoded_path'], low=profile['low'], old_row=old,
                            sr_seconds=sr['seconds'], metric_seconds=time.perf_counter()-started,
                            **{k:metric[k] for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                        value, comparison = score(case['baseline'], row); row.update(worst_matched_percent=value, matched=comparison)
                        row.update(D1_gain=row['d1_psnr']-old['d1_psnr'], D2_gain=row['d2_psnr']-old['d2_psnr'])
                        if r1 == 1. and candidate['n0'] == n0:
                            if any(row[k] != old[k] for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')):
                                raise RuntimeError('SR対照のMPEG結果が保存済みActualと不一致')
                        rows.append(row); save_json(f/('row_%d_%d.json' % (candidate['n0'],target1)), row)
                        with (out/'progress.jsonl').open('a') as journal: journal.write(json.dumps(row)+'\n')
                        print(cloud, voxel, round(row['ratio0'],4), round(row['ratio1'],4),
                            'D1/D2 gain', row['D1_gain'], row['D2_gain'], 'worst', value, flush=True)
        save_json(out/'completed.json', dict(rows=rows, direct_candidates=len(rows),
            fresh_entropy_encodes=0, actual_legal_realization_pending=True))
        frame = pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows])
        frame.to_csv(out/'direct_SR.csv', index=False)
        winners = frame.loc[frame.groupby(['cloud','voxel_size']).worst_matched_percent.idxmin()]
        winners.to_csv(out/'direct_winners.csv', index=False); print(winners.to_string(index=False), flush=True)
    finally: worker.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output.resolve())
