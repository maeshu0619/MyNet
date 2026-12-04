"""GT・42.pth・探索履歴を使わず、選択済みmain/sideだけを独立復号する。"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.worker import Worker
from utils.bdrate.io import save_json,sha256


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--main',type=Path,required=True);p.add_argument('--side',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    worker=Worker(a.output/'worker')
    try:
        result=worker.request('profile',a.output/'decoded',main=str(a.main.resolve()),side=str(a.side.resolve()))
        save_json(a.output/'decode_only.json',dict(result=result,main_sha256=sha256(a.main),side_sha256=sha256(a.side),
            physical_bits=8*(a.main.stat().st_size+a.side.stat().st_size),GT_used=False,
            source42_used=False,candidate_identifier_required=False))
        print(result['decoded_path'])
    finally:worker.close()
