"""保存済み座標変更からCodec入力同値のAdd/Prune対を作る診断対照。"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from models.route6.codec import Codec
from models.route6.geometry import GeometryReference
from models.route6.learning import objective,rd_slopes
from models.route6.runtime import METRIC
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.metrics import evaluate
from experiments.route6_diagnosis.structure import null_adjust_coordinates,saved_counts


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--actual',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    previous=Path('/data/maejima/log/independent_experiments/route6_final_20261203_18updates_checked')
    worker=Codec(a.output/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python','cpu',reuse=[previous]);rows=[]
    try:
        full_report=json.loads((previous/'validation_reference_all.json').read_text())
        for cloud in ['longdress_vox10_1151','loot_vox10_1100']:
            frame=previous/'frames'/cloud;v=1.;base=frame/'v_1.0';q=read_vertices(base/'codec_grid.ply')[0]
            plan=json.loads((a.actual/'validation'/cloud/'1.0/plan.json').read_text())
            source_case=next(c for c in full_report['results']if Path(c['source']).stem==cloud)
            original_plan=next(r for r in source_case['mine']if r['voxel_size']==1.)
            full=read_vertices(previous/'validation_reference_all'/cloud/'1.0/MINE_grid.ply')[0]
            mine,proof=null_adjust_coordinates(full,plan['candidates'],32,undo=True)
            folder=a.output/cloud;folder.mkdir();write_geometry(folder/'MINE_grid.ply',mine)
            actual=worker.encode(folder/'MINE_grid.ply',folder/'codec',v)
            before=original_plan['actual'];gt=json.loads((base/'baseline.json').read_text())
            normals_path=frame/'normals.ply';xyz,vertices=read_vertices(normals_path);normals=np.c_[vertices['nx'],vertices['ny'],vertices['nz']]
            ref=GeometryReference(xyz,normals,q);geometry=ref.full(mine);original_geometry=ref.full(full)
            metric=folder/'metric';metric.mkdir();quality=evaluate(frame/'GT.ply',actual['decoded_path'],metric,METRIC,1023.,str(normals_path))
            decoded=read_vertices(actual['decoded_path'])[0];original_decoded=read_vertices(before['decoded_path'])[0]
            eq=np.array_equal(np.unique(decoded,axis=0),np.unique(original_decoded,axis=0))
            # この診断の係数をValidationで再較正しない。既存訓練GTの固定傾きを使う。
            training=ROOT/'experiments/route6/run04/frames'/('longdress_vox10_1056'if cloud.startswith('longdress')else'loot_vox10_1005')
            baselines=[json.loads(p.read_text())for p in training.glob('v_*/baseline.json')];slopes=rd_slopes(baselines)
            cost=objective(actual['bits'],gt['bits'],quality,gt,{m:slopes[m][1.]for m in ['d1','d2']},
                np.mean([geometry['d1_mse'],geometry['d2_mse']]),.5)
            record=dict(source=cloud,proof=proof,Actual=actual,GT_bits=gt['bits'],original_plan=original_plan,
                main_stream_identical=sha256(actual['streams'][0])==sha256(before['streams'][0]),
                decoded_set_equal=eq,GT_quality=gt,MINE_quality=quality,input_geometry=geometry,original_input_geometry=original_geometry,Route6_cost=cost,
                actual_counts=saved_counts(Path(actual['streams'][1])),role='constructed diagnostic null subset, NOT a learned-policy result')
            rows.append(record);save_json(folder/'row.json',record);print(cloud,'decoded equal',eq,'C',cost['Actual_C'],'edit penalty',cost['edit_geometry_term'],flush=True)
        save_json(a.output/'completed.json',dict(cases=rows,new_encodes=worker.fresh_encodes,cache_hits=worker.cache_hits))
    finally:worker.close()


if __name__=='__main__':main()
