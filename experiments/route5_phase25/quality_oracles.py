"""Original-GT MPEG D1/D2 of saved-stream Oracle decodes; no codec encodes."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.utils.loss.conditional_rd_metrics import measure
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from utils.bdrate.io import read_vertices,save_json


def main():
    root=Path(__file__).resolve().parent;out=root/'oracle_quality';out.mkdir(exist_ok=False)
    records=json.loads((root/'oracle_decode/completed.json').read_text())['records'];all_results=[]
    for r in records:
        source=r['Original_GT'];baseline=None
        for parent in [ROOT/'experiments/route5_phase2/actual_smoke/observations',root/'family_actual/observations']:
            for path in parent.glob('*/frame.json'):
                data=json.loads(path.read_text())
                if data['source']==source:baseline=data['actual']
        if baseline is None:raise RuntimeError('Missing saved original baseline')
        reference=ExactGeometryReference(read_vertices(source)[0]);folder=out/('frame%d'%r['frame']);folder.mkdir()
        settings=dict(rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(folder/'normals'),resolution=1023.,rd_metric_threads=1)
        values={}
        for label,decoded in [('baseline',baseline['decoded_path']),('MINE',r['decoded'])]:
            destination=folder/label;destination.mkdir()
            values[label]=measure(None,dict(conditional_settings=settings,conditional_gt=source,output_dir=str(destination)),reference,decoded)
        result=dict(source=source,frame=r['frame'],quality=values,
            delta_D1_PSNR=values['MINE']['sparsepcgc_decoded_d1_psnr']-values['baseline']['sparsepcgc_decoded_d1_psnr'],
            delta_D2_PSNR=values['MINE']['sparsepcgc_decoded_d2_psnr']-values['baseline']['sparsepcgc_decoded_d2_psnr'],
            estimated_normals=True,scope='diagnostic Oracle Add32, not learned inference; no BD-rate measured')
        all_results.append(result);save_json(folder/'quality.json',result)
        print(r['frame'],result['delta_D1_PSNR'],result['delta_D2_PSNR'],flush=True)
    save_json(out/'completed.json',dict(records=all_results,new_encodes=0,PSNR_measurements=4))


if __name__=='__main__':main()
