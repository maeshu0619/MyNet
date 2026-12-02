"""Nativeで一度復号したX2順序を固定し、SRだけ再評価する限定診断。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route5_spatial.sr_diagnosis import cached_frame,counts,correct_counts
from models.utils.loss.conditional_rd_metrics import measure
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from utils.bdrate.io import read_vertices,write_geometry,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wait-for',type=Path);a=p.parse_args()
    if a.wait_for:
        while not a.wait_for.exists():time.sleep(5)
    root=a.output;root.mkdir(parents=True,exist_ok=False);data=json.loads((a.prior/'completed.json').read_text());rows=[]
    shutil.copytree(a.prior/'normals',root/'normals');codec=SRDiagnosticCodec(root/'worker')
    def quality(source,reference,decoded,folder):
        folder.mkdir();return measure(None,dict(conditional_gt=source,output_dir=str(folder),conditional_settings=dict(
            rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),reference,decoded)
    try:
        for saved in [r for r in data['rows']if r['kind']=='saved_Rate_Plan']:
            step=saved['step'];folder=root/('step_%d'%step);folder.mkdir();prior=a.prior/('step_%d'%step)
            # 以前のdecodeは再利用されている場合があるため、equivalence用requestから遡る。
            independent=prior/'independent/result.json'
            if not independent.exists():
                independent=Path('/data/maejima/log/20261202/route5_spatial_sr01/step_24/independent/result.json')if step==24 else independent
            native=json.loads(independent.read_text());record=json.loads((Path('/data/maejima/log/20261202/route5_bundle_train01')/('step_%06d'%step)/'update.json').read_text())['views'][0]
            source=record['source'];frame=cached_frame(source);reference=ExactGeometryReference(read_vertices(source)[0]);points=read_vertices(prior/'MINE.ply')[0].astype(np.int64)
            base=codec.request('sr',folder/'native_order',low_coordinates=native['low_coordinates'],counts=counts(points)[:2])
            if not np.array_equal(np.load(base['tensor_low_coordinates']),np.load(native['low_coordinates'])):raise RuntimeError('NativeとSparseTensorの入力順序不一致')
            if not np.array_equal(np.unique(read_vertices(base['decoded_path'])[0],axis=0),np.unique(read_vertices(native['decoded_path'])[0],axis=0)):raise RuntimeError('同じNative順序でもSR復元不一致')
            rows.append(dict(step=step,kind='Native_order_control',exact=True,**base))
            n0,n1,n2=counts(points);gt0,gt1=record['before_counts'][0][:2]
            candidates=[('N1_minus16',n0,n1-16),('restore_counts_feasible',gt0,gt1)]
            for label,c0,c1 in candidates:
                corrected=correct_counts(points,c0,c1,713,fit_count_budget=True)
                if corrected is None:rows.append(dict(step=step,kind=label,status='infeasible'));continue
                edited,ops=corrected;write_geometry(folder/(label+'.ply'),edited)
                result=codec.request('sr',folder/label,low_coordinates=native['low_coordinates'],counts=counts(edited)[:2])
                metrics=quality(source,reference,result['decoded_path'],folder/(label+'_metric'))
                row=dict(step=step,kind=label,source=source,counts=counts(edited),operations=ops,
                    quality=metrics,CD=reference.measure(edited,workers=2)['chamfer'],direct=result,bits=None,
                    teacher='訓練frameのcounts制約診断。NNが自律選択したPlanではない。')
                # 品質両方が厳密に改善した場合だけ、同じX2のActual streamも照合する。
                if all(metrics['sparsepcgc_decoded_'+m+'_psnr']>saved['quality']['sparsepcgc_decoded_'+m+'_psnr']for m in('d1','d2')):
                    actual=codec.request('encode',folder/(label+'_Actual'),source=str(folder/(label+'.ply')))
                    equal=np.array_equal(np.unique(read_vertices(actual['decoded_path'])[0],axis=0),np.unique(read_vertices(result['decoded_path'])[0],axis=0))
                    if not equal:raise RuntimeError('補正Planの独立Actual/Native順序SRが不一致')
                    row.update(bits=actual['bits'],Actual=actual,direct_equals_Actual=equal)
                rows.append(row);save_json(folder/(label+'_diagnostic.json'),row)
            print('ORDERED_SR',step,flush=True)
        save_json(root/'completed.json',dict(rows=rows,Actual_encodes=codec.actual_calls,decoder_entropy_calls_per_SR_request=0,
            caveat='Native順序のX2を得る初回Actual復号が別途必要。新しいX2構造のNative順序を無償で取得できるとは主張しない。'))
    finally:codec.close()


if __name__=='__main__':main()
