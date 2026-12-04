"""SR点数候補を合法X0 Add/Pruneで実現し、総streamと実復号品質を確認する。"""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from utils.bdrate.io import read_vertices,write_geometry,save_json
from experiments.native_rd_search.pilot import PREV,PRUNE,load,header,quality,score
from experiments.native_rd_search.worker import Worker
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route6_diagnosis.structure import compare


def confirm(worker,row,folder):
    folder.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    cloud=row['cloud'];v=row['voxel_size'];old=row['old_row']
    source=PRUNE/'validation'/cloud/str(v)/'MINE_grid.ply'
    original=read_vertices(source)[0].astype(np.int64)
    candidate=correct_counts(original,row['n0'],row['n1'],0,fit_count_budget=True)
    if candidate is None:
        result=dict(status='infeasible',candidate=row);save_json(folder/'confirmation.json',result);return result
    coords,ops=candidate;change=compare(original,coords)
    if not change['X2_unchanged']or [change['N0_after'],change['N1_after']]!=[row['n0'],row['n1']]:
        raise RuntimeError('合法count実現が要求Native入力を満たさない')
    source=folder/'MINE_grid.ply';write_geometry(source,coords)
    actual=worker.request('encode',folder/'codec',source=str(source),voxel=v)
    if header(actual['streams'][1])['counts']!=[row['n0'],row['n1']]:raise RuntimeError('side counts不一致')
    expected=np.unique(read_vertices(row['decoded_path'])[0],axis=0)
    decoded=np.unique(read_vertices(actual['decoded_path'])[0],axis=0)
    same=np.array_equal(expected,decoded)
    metric=quality(PREV/'frames'/cloud,actual['decoded_path'],folder/'metric')
    case=next(c for c in load(PREV/'validation_final.json')['results']if Path(c['source']).stem==cloud)
    gtrow=next(r for r in case['baseline']if r['voxel_size']==v)
    gt=read_vertices(PREV/'frames'/cloud/'GT.ply')[0];physical=coords*v
    cd=float(np.mean(cKDTree(physical).query(gt,workers=2)[0]**2)+np.mean(cKDTree(gt).query(physical,workers=2)[0]**2))
    result=dict(status='ok',cloud=cloud,voxel_size=v,actual=actual,bits=actual['bits'],bpp=actual['bits']/len(gt),
        n0=row['n0'],n1=row['n1'],ratio0=row['ratio0'],ratio1=row['ratio1'],
        direct_equals_Actual=same,legal_operations=ops,change_from_Prune=change,CD=cd,
        C=100*(actual['bits']/gtrow['bits']-1),bits_delta_from_Prune=actual['bits']-old['bits'],
        **{k:metric[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')},seconds=time.perf_counter()-started,
        candidate_source=row['decoded_path'])
    worst,matched=score(case['baseline'],result);result.update(worst_matched_percent=worst,matched=matched,
        D1_gain=result['d1_psnr']-old['d1_psnr'],D2_gain=result['d2_psnr']-old['d2_psnr'])
    save_json(folder/'confirmation.json',result)
    print('CONFIRMED',cloud,v,'counts',row['ratio0'],row['ratio1'],'same',same,'C',result['C'],
        'gain',result['D1_gain'],result['D2_gain'],'worst',worst,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--row',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);worker=Worker(a.output/'worker')
    try:confirm(worker,load(a.row),a.output/'confirmed')
    finally:worker.close()
