"""N0固定/N1変更の合法再配置対照。旧診断の一時的counts制約を修正して再検証。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route5_spatial.sr_diagnosis import correct_counts,counts,cached_frame
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from models.utils.loss.conditional_rd_metrics import measure
from utils.bdrate.io import read_vertices,write_geometry,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--wait-for',type=Path,required=True);a=p.parse_args()
    while not a.wait_for.exists():time.sleep(5)
    root=a.output;root.mkdir(parents=True,exist_ok=False);prior=Path('/data/maejima/log/20261202/route5_spatial_sr03');shutil.copytree(prior/'normals',root/'normals')
    data=json.loads((prior/'completed.json').read_text());rows=[];codec=SRDiagnosticCodec(root/'worker')
    try:
        for base in [r for r in data['rows']if r['kind']=='saved_Rate_Plan']:
            step=base['step'];folder=root/('step_%d'%step);folder.mkdir();record=json.loads((Path('/data/maejima/log/20261202/route5_bundle_train01')/('step_%06d'%step)/'update.json').read_text())['views'][0]
            frame=cached_frame(record['source']);points=read_vertices(prior/('step_%d'%step)/'MINE.ply')[0].astype(np.int64);n0,n1,n2=counts(points)
            result=correct_counts(points,n0,n1-16,713,fit_count_budget=True)
            if result is None:raise RuntimeError('修正後もN1対照を合法構成できない')
            edited,ops=result;write_geometry(folder/'corrected.ply',edited)
            native_folder=Path('/data/maejima/log/20261202/route5_spatial_ordered01')/('step_%d'%step)/'native_order'
            low=np.load(native_folder/'input_X2_order.npy');np.save(folder/'X2.npy',low)
            sr=codec.request('sr',folder/'sr',low_coordinates=str(folder/'X2.npy'),counts=counts(edited)[:2])
            metric=folder/'metric';metric.mkdir();quality=measure(None,dict(conditional_gt=record['source'],output_dir=str(metric),conditional_settings=dict(
                rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),frame['reference'],sr['decoded_path'])
            row=dict(step=step,kind='N0_fixed_N1_minus16',counts=counts(edited),operations=ops,quality=quality,SR=sr,
                CD=frame['reference'].measure(edited,workers=2)['chamfer'],bits=None)
            if all(quality['sparsepcgc_decoded_'+m+'_psnr']>base['quality']['sparsepcgc_decoded_'+m+'_psnr']for m in('d1','d2')):
                actual=codec.request('encode',folder/'Actual',source=str(folder/'corrected.ply'))
                if not np.array_equal(np.unique(read_vertices(actual['decoded_path'])[0],axis=0),np.unique(read_vertices(sr['decoded_path'])[0],axis=0)):raise RuntimeError('SR/Actual座標不一致')
                row.update(bits=actual['bits'],Actual=actual)
            rows.append(row);print('N1_CONTROL',step,quality['sparsepcgc_decoded_d1_psnr'],quality['sparsepcgc_decoded_d2_psnr'],flush=True)
        save_json(root/'completed.json',dict(rows=rows,Actual_encodes=codec.actual_calls,
            correction='以前のinfeasibleは一時的N0減少を許さなかった診断実装による。合法なAdd+Prune再配置を許して再検証。旧ログは保存。'))
    finally:codec.close()


if __name__=='__main__':main()
