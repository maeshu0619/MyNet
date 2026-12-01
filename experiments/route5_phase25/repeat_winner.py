"""Repeat the first on-policy negative result once; no candidate search/training."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import save_json,sha256
from diagnose import context_delta
from models.utils.loss.conditional_rd_metrics import measure
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from utils.bdrate.io import read_vertices


def main():
    here=Path(__file__).resolve().parent;root=here/'on_policy_repeat';root.mkdir(exist_ok=False)
    original=here/'multiscale_training/context-stratified/step_00'
    record=json.loads((original/'post_update.json').read_text());old=json.loads((original/'codec/result.json').read_text())
    codec=Route5ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    try:repeated=codec.encode(original/'MINE.ply',root/'codec',context=True,decode=True)
    finally:codec.close()
    baseline=None
    for path in (ROOT/'experiments/route5_phase2/actual_smoke/observations').glob('*/frame.json'):
        data=json.loads(path.read_text())
        if data['source']==record['frame']:baseline=data['actual']
    if baseline is None:raise RuntimeError('Missing original baseline')
    same=[sha256(a)==sha256(b)for a,b in zip(old['streams'],repeated['streams'])]
    nll=context_delta(baseline['native_context'],repeated['native_context'])
    reference=ExactGeometryReference(read_vertices(record['frame'])[0]);quality={}
    settings=dict(rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)
    for label,path in [('baseline',baseline['decoded_path']),('MINE',repeated['decoded_path'])]:
        folder=root/label;folder.mkdir()
        quality[label]=measure(None,dict(conditional_settings=settings,conditional_gt=record['frame'],output_dir=str(folder)),reference,path)
    save_json(root/'completed.json',dict(new_encodes=1,new_decodes=1,PSNR_measurements=2,
        original_bits=old['bits'],repeat_bits=repeated['bits'],stream_bytes_equal=same,
        repeated_rate_percent=100.*(repeated['bits']/baseline['bits']-1.),context=nll,quality=quality,
        performance_qualified=False,scope='Repeatability of one tiny on-policy gain, not a BD-rate result'))


if __name__=='__main__':main()
