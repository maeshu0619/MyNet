"""Route6幾何評価をNative MPEGと照合し、差分D1の誤差と時間を保存。"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.route6.geometry import GeometryReference
from utils.bdrate.io import read_vertices,write_geometry,save_json,_ply_module
from utils.bdrate.metrics import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);results=[]
    rng=np.random.RandomState(42)
    for label,points in [('plane',np.array([(x,y,0.)for x in range(8)for y in range(8)])),
                         ('irregular',rng.uniform(0,8,(100,3)))]:
        folder=a.output/label;folder.mkdir();n=rng.normal(size=points.shape);n=n/np.linalg.norm(n,axis=1,keepdims=True)
        if label=='plane':n[:]=[0.,0.,1.]
        n=n.astype(np.float32);mine=points.copy();mine[:8]+=[.15,.1,.2];mine=mine[1:]
        write_geometry(folder/'GT.ply',points);write_geometry(folder/'MINE.ply',mine)
        _ply_module().write_ply(str(folder/'normals.ply'),[points,n],['x','y','z','nx','ny','nz'])
        ref=GeometryReference(points,n,points);start=time.perf_counter();full=ref.full(mine);full_seconds=time.perf_counter()-start
        delta=ref.d1(mine);metric=folder/'metric';metric.mkdir()
        native=evaluate(folder/'GT.ply',folder/'MINE.ply',metric,'/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',1023.,str(folder/'normals.ply'))
        errors={m:abs(full[m+'_mse']-native[m+'_mse'])for m in ('d1','d2')}
        # MPEGの出力MSEはテキスト精度なので、その量子化幅で照合する。
        matched=all(np.isclose(full[m+'_mse'],native[m+'_mse'],rtol=2e-5,atol=1e-8)for m in ('d1','d2'))
        results.append(dict(label=label,full=full,delta=delta,native=native,errors=errors,matched=bool(matched),full_seconds=full_seconds))
        if not matched:raise RuntimeError('MPEG幾何一致失敗: '+str(results[-1]))
    save_json(a.output/'checks.json',dict(cases=results,all_MPEG_aligned=True,scope='small fixtures; real-data validation also required'))


if __name__=='__main__':main()
