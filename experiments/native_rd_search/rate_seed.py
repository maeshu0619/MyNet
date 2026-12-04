"""第3巡のRate側対照。42.pthのAdd/Prune構造を維持しSR点数だけを協調最適化する。"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.pilot import PREV,PRUNE,load,quality
from experiments.route4_frozen_rd.common import compose
from utils.bdrate.io import read_vertices,write_geometry,save_json
from experiments.route6_diagnosis.structure import compare


def main(a):
    run=Experiment(SimpleNamespace(output=a.output,rule=a.rule,resume=a.resume,reuse=[],split='validation',
        frame_index=a.frame_index,exposure=None));results=[]
    try:
        source=run.sources[0];gtfolder,base=run.stage_frame(source)
        for v in a.voxels:
            b=next(r for r in base if r['voxel_size']==v);f=run.root/'seeds'/source.stem/str(v);f.mkdir(parents=True,exist_ok=True)
            path=f/'MINE_grid.ply'
            if(f/'row.json').exists():row=load(f/'row.json')
            else:
                grid=read_vertices(gtfolder/('v_'+str(v))/'grid.ply')[0]
                candidates=load(PRUNE/'validation'/source.stem/str(v)/'plan.json')['candidates']
                points,audit=compose(grid,candidates,1.,('Add','Prune'))
                write_geometry(path,points);save_json(f/'plan.json',dict(audit=audit,
                    source='frozen original42 full-plan capture; legal Add/Prune subset; Adjust0; no budget redistribution'))
                actual=run.native().request('encode',f/'codec',source=str(path),voxel=v,profile=True)
                q=quality(gtfolder,actual['decoded_path'],f/'metric')
                row=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/(b['bits']/b['bpp']),actual=actual,
                    counts=audit['counts'],structure_from_GT=compare(grid,points),reference_method='42_AddPrune_NoAdjust',
                    C=100*(actual['bits']/b['bits']-1),**{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                save_json(f/'row.json',row)
            cf=run.root/'results'/source.stem/str(v);cf.mkdir(parents=True,exist_ok=True)
            result=load(cf/'selected.json')if(cf/'selected.json').exists()else run.choose(source,gtfolder,base,row,path,v,cf)
            results.append(result)
        save_json(run.root/'completed.json',dict(results=results,role='Validationの3点診断。BD-rateではない。'))
    finally:
        if run.worker is not None:run.worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rule',type=Path,required=True)
    p.add_argument('--frame-index',type=int,default=0);p.add_argument('--voxels',type=float,nargs='+',default=[1.5,2.,3.]);p.add_argument('--resume',action='store_true')
    main(p.parse_args())
