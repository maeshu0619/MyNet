"""Re-encode the SAME measured MINE with the grid-preserving input bridge."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--prior-evaluation',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    o=p.parse_args();o.out.mkdir(parents=True,exist_ok=False)
    from utils.bdrate.codecs import encode_decode
    from utils.bdrate.io import sha256,save_json
    from utils.bdrate.metrics import evaluate
    rows=[json.loads(v) for v in (o.prior_evaluation/'rd_points.jsonl').read_text().splitlines()]
    old=next(r for r in rows if r['series']=='MINE' and r['rate_index']==1)
    request=json.loads((o.prior_evaluation/'cloud_0000/01_MINE/codec_request.json').read_text())
    source=Path(old['source_path']);before_sha=sha256(source)
    folder=o.out/'roundtrip';folder.mkdir()
    result=encode_decode('SparsePCGC',source,folder,old['parameters'],request['settings'])
    normal='/data/maejima/log/independent_experiments/20261116_multicondition_swhq99tm/holdout_normals.ply'
    metric_folder=o.out/'metrics';metric_folder.mkdir()
    metric=evaluate(old['cloud'],result['decoded_path'],metric_folder,request['settings']['pc_error'],1023.,normal)
    summary=dict(same_mine_input_sha256=before_sha,source_unchanged=sha256(source)==before_sha,
        before=old,after=dict(result,**metric),new_training_or_action_changes=False)
    save_json(o.out/'summary.json',summary)
    print(json.dumps(dict(before_points=old['decoded_points'],after_points=result['decoded_points'],
        before_d1=old['d1_psnr'],after_d1=metric['d1_psnr'],before_d2=old['d2_psnr'],after_d2=metric['d2_psnr'],
        before_bits=old['bits'],after_bits=result['bits'])),flush=True)

if __name__=='__main__':main()
