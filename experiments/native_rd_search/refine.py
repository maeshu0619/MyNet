"""第1巡で確認された点数依存性を、独立した構造品質仮説として拡張検証する。"""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.pilot import PREV, PRUNE, load, header, quality, score
from experiments.native_rd_search.worker import Worker
from utils.bdrate.io import save_json


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    save_json(a.output/'protocol.json',dict(round='SR-count RDO refinement',
        rationale='5%N0/2%N1低減で両PSNR改善をActualで確認。単なる候補増加ではなくNativeの2段階選択の過剰復元を検証。',
        n1_ratios=[.85,.9,.95,1.05],n0_ratios=[.8,.9,1.,1.1],split='Validation only',
        policy_network_training=False,guarantee=False))
    worker=Worker(a.output/'worker');rows=[]
    try:
        for case in load(PREV/'validation_final.json')['results']:
            cloud=Path(case['source']).stem
            for v in (1.5,2.,3.):
                old=load(PRUNE/'validation'/cloud/str(v)/'row.json');h=header(old['actual']['streams'][1]);n0,n1=h['counts']
                folder=a.output/cloud/str(v);folder.mkdir(parents=True)
                cached=a.reuse/cloud/str(v)/'profile/result.json'
                # 第1巡が同時進行の場合も、既存のprofile作成完了だけ待つ。Actualは重複しない。
                deadline=time.monotonic()+3600
                while not cached.exists():
                    if time.monotonic()>deadline:raise TimeoutError(str(cached))
                    time.sleep(1)
                low=load(cached)['low']
                for r1 in (.85,.9,.95,1.05):
                    target1=round(n1*r1);n0s=[round(n0*r)for r in (.8,.9,1.,1.1)]
                    sr=worker.request('sr_grid',folder/('n1_'+str(target1)),low=low,n1=target1,n0s=n0s,voxel=v,origin=h['origin'])
                    for c in sr['rows']:
                        q=quality(PREV/'frames'/cloud,c['decoded_path'],folder/('metric_%d_%d'%(c['n0'],target1)))
                        row=dict(cloud=cloud,voxel_size=v,n0=c['n0'],n1=target1,ratio0=c['n0']/n0,ratio1=target1/n1,
                            bits=old['bits'],old_row=old,low=low,decoded_path=c['decoded_path'],
                            sr_seconds=sr['seconds'],rate_pending_actual_confirmation=True,
                            **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                        worst,matched=score(case['baseline'],row);row.update(worst_matched_percent=worst,matched=matched,
                            D1_gain=row['d1_psnr']-old['d1_psnr'],D2_gain=row['d2_psnr']-old['d2_psnr'])
                        save_json(folder/('row_%d_%d.json'%(c['n0'],target1)),row);rows.append(row)
                        with(a.output/'progress.jsonl').open('a')as log:log.write(__import__('json').dumps(row)+'\n')
                        print(cloud,v,round(row['ratio0'],3),round(row['ratio1'],3),
                            'gain',row['D1_gain'],row['D2_gain'],'worst',worst,flush=True)
        save_json(a.output/'completed.json',dict(rows=rows,fresh_entropy_encodes=0))
    finally:worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
