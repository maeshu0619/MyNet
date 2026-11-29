"""Verify an existing release build against saved pc_error 0.13.4 measurements."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from utils.bdrate.metrics import evaluate
from utils.bdrate.io import save_json,sha256
from experiments.route4_frozen_rd.runner import PREVIOUS,VALIDATION


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    out=a.root/'metric_release_control';out.mkdir()
    binary=Path('/data/maejima/log/mynet_tools/pc_error_v0.13.4_release')
    rows=[json.loads(l) for l in (PREVIOUS/'rd_points.jsonl').read_text().splitlines()]
    checks=[]
    for i,r in enumerate(rows):
        if r['cloud']!=VALIDATION[0]:continue
        folder=out/str(i);folder.mkdir()
        normals=a.root/'normals'/Path(r['cloud']).stem/'normals.ply'
        result=evaluate(r['cloud'],r['decoded_path'],folder,str(binary),1023.,str(normals))
        equal={k:result[k]==r[k] for k in ['d1_psnr','d2_psnr','d1_mse','d2_mse']}
        checks.append(dict(parameters=r['parameters'],series=r['series'],exact_text_values_equal=equal,
            original={k:r[k] for k in equal},release={k:result[k] for k in equal}))
        print('METRIC_CONTROL',len(checks),equal,flush=True)
    save_json(a.root/'metric_release_control.json',dict(binary=str(binary),sha256=sha256(binary),
        cases=len(checks),all_identical=all(all(r['exact_text_values_equal'].values()) for r in checks),checks=checks,
        interpretation='Same saved decoded geometry and Original normals, no codec or Network changes'))


if __name__=='__main__':main()
