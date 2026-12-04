"""第3巡：X2の精度改善とSR countによる被覆回復を協調させる限定Validation診断。"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.pilot import PREV,PRUNE,load
from utils.bdrate.io import save_json


def main(a):
    run=Experiment(SimpleNamespace(output=a.output,rule=a.rule,resume=a.resume,reuse=a.reuse,split='validation',
        frame_index=a.frame_index,exposure=None))
    results=[]
    try:
        source=run.sources[0];gtfolder,base=run.stage_frame(source)
        for v in a.voxels:
            oldfolder=(PRUNE/'validation'/source.stem/str(v))if a.reference=='prune'else a.coarse/source.stem/str(v)/'prune_SR_coverage_0.01'
            old=load(oldfolder/'row.json');old['reference_method']='Prune100'if a.reference=='prune'else'SR_coverage_X2_Prune1percent'
            b=next(r for r in base if r['voxel_size']==v);old['bpp']=old['bits']/ (b['bits']/b['bpp'])
            f=run.root/'results'/source.stem/str(v);f.mkdir(parents=True,exist_ok=True)
            result=load(f/'selected.json')if(f/'selected.json').exists()else run.choose(source,gtfolder,base,old,
                oldfolder/'MINE_grid.ply',v,f)
            results.append(result)
        save_json(run.root/'completed.json',dict(results=results,role='指定Validation条件の有限点診断。BD-rateではない。'))
    finally:
        if run.worker is not None:run.worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rule',type=Path,required=True)
    p.add_argument('--coarse',type=Path);p.add_argument('--frame-index',type=int,default=0);p.add_argument('--resume',action='store_true')
    p.add_argument('--voxels',type=float,nargs='+',default=[1.5,2.,3.])
    p.add_argument('--reference',choices=['coarse','prune'],default='coarse');p.add_argument('--reuse',nargs='*',default=[])
    main(p.parse_args())
