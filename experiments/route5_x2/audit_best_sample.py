"""学習中の最良sampleを診断する。事後選択を通常推論性能とは扱わない。"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,read_vertices,write_geometry,sha256
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.route5_actual import default_settings
from models.utils.loss.conditional_rd_metrics import measure
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from experiments.route5_phase26.stream_audit import breakdown


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);root=args.output.resolve()
    rows=[json.loads(s)for s in(args.run/'steps.jsonl').read_text().splitlines()]
    record=min((v for r in rows for v in r['views']),key=lambda v:v['rate_percent'])
    if record['rate_percent']>=0:
        save_json(root/'no_negative_sample.json',dict(reason='負Rateサンプルなし'));return
    source=record['source'];raw=read_vertices(source)[0];base=np.unique(raw,axis=0);op=record['operations']
    keep=np.ones(len(base),dtype=bool);keep[op['source_indices']]=False
    points=np.unique(np.concatenate((base[keep],np.asarray(op['add_coordinates']).reshape(-1,3))),axis=0)
    mine=root/'MINE.ply';write_geometry(mine,points)
    if sha256(mine)!=record['MINE_input_sha256']:raise ValueError('選択済みPlanの復元hashが不一致')
    run_config=json.loads((args.run/'config.json').read_text());search=[args.run/'frames']+[Path(p)for p in run_config['arguments']['route5_reuse_frames']]
    gt=None
    for parent in search:
        for path in(parent/'observations').glob('*/frame.json'):
            f=json.loads(path.read_text())
            if f['source']==source:gt=f['actual'];break
        if gt is not None:break
    if gt is None:raise ValueError('対応するGT Actualが見つからない')
    codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    try:actual=codec.encode(mine,root/'codec',context=True,decode=True)
    finally:codec.close()
    quality={};reference=ExactGeometryReference(raw)
    for label,x in [('GT',gt),('MINE',actual)]:
        folder=root/label;folder.mkdir()
        quality[label]=measure(None,dict(conditional_gt=source,output_dir=str(folder),conditional_settings=dict(
            rd_pc_error=run_config['config']['pc_error'],rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),reference,x['decoded_path'])
    before=breakdown(gt);after=breakdown(actual)
    save_json(root/'diagnostic.json',dict(source=source,selection='全学習sample中の最良値を事後選択した診断。固定Validation/未知点群推論とは別。',
        original_record=record,reencoded_bits=actual['bits'],recorded_bits=record['MINE_bits'],reencode_bits_equal=actual['bits']==record['MINE_bits'],
        quality=quality,GT_stream=before,MINE_stream=after,
        physical_bits_delta=actual['bits']-gt['bits'],integer_CDF_NLL_delta=after['total_integer_CDF_NLL']-before['total_integer_CDF_NLL'],
        Actual_new_encodes=1,CD=reference.measure(points)['chamfer']))


if __name__=='__main__':main()
