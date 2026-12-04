"""訓練frameでA/B/C/Dを同一条件Actual比較。Testや係数選定には使わない。"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.route6.model import configuration,load_model,forward,DEFAULT_CHECKPOINT
from models.route6.codec import Codec
from models.route6.runtime import DATA,METRIC
from utils.bdrate.io import read_vertices,write_geometry,save_json,_ply_module
from utils.bdrate.grid_route import quantize_original
from utils.bdrate.metrics import evaluate
from utils.bdrate.metrics import parse_pc_error
from experiments.route4_frozen_rd.common import compose
from experiments.route4_frozen_rd.normals import orient_signs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=a.resume);torch.set_num_threads(8);torch.manual_seed(42)
    source=DATA/'longdress/longdress_vox10_1056.ply';xyz=read_vertices(source)[0]
    import open3d as o3d
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz);cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    normals,_=orient_signs(xyz,np.asarray(cloud.normals).astype(np.float32));normals=normals.astype(np.float32)
    if not (out/'GT.ply').exists():
        write_geometry(out/'GT.ply',xyz);_ply_module().write_ply(str(out/'normals.ply'),[xyz,normals],['x','y','z','nx','ny','nz'])
    elif not np.array_equal(read_vertices(out/'GT.ply')[0],xyz):raise RuntimeError('再開GTが異なる')
    args=configuration(out/'model');args.route6_allow_adjust=True;model=load_model(DEFAULT_CHECKPOINT,args)
    worker=out/('worker_resume_'+str(time.time_ns())if a.resume else 'worker')
    codec=Codec(worker,'/home/maejima/miniconda3/envs/sparsepcgc/bin/python','cpu');rows=[]
    def measure(grid,folder,v):
        if (folder/'actual/result.json').exists() and (folder/'metric/pc_error.stdout.txt').exists():
            if not np.array_equal(read_vertices(folder/'grid.ply')[0],grid):raise RuntimeError('再利用gridが異なる')
            actual=json.loads((folder/'actual/result.json').read_text())
            return dict(actual=actual,**parse_pc_error((folder/'metric/pc_error.stdout.txt').read_text()))
        folder.mkdir(parents=True);write_geometry(folder/'grid.ply',grid)
        actual=codec.encode(folder/'grid.ply',folder/'actual',v,context=folder.name=='GT')
        (folder/'metric').mkdir();quality=evaluate(out/'GT.ply',actual['decoded_path'],folder/'metric',METRIC,1023.,str(out/'normals.ply'))
        return dict(actual=actual,**quality)
    try:
        for v in [2.,4.]:
            folder=out/str(v);folder.mkdir(exist_ok=a.resume);grid=quantize_original(xyz,v)
            gt=measure(grid,folder/'GT',v)
            with torch.no_grad():
                args.route6_allow_adjust=True;args.route6_redistribute_adjust=False
                all_grid,debug,_=forward(model,grid,folder/'GT/grid.ply',gt['actual']['native_context'],v,False)
                plan=debug['single_plan_shadow_teacher']['candidates'];p,pa=compose(grid,plan,1.,('Add','Prune','Adjust'))
                if not np.array_equal(np.unique(all_grid,axis=0),np.unique(p,axis=0)):raise RuntimeError('Plan再合成が元NN出力と不一致')
                b,ba=compose(grid,plan,1.,('Add','Prune'));c,ca=compose(grid,plan,1.,('Prune',))
                args.route6_allow_adjust=False;args.route6_redistribute_adjust=True
                d,dd,_=forward(model,grid,folder/'GT/grid.ply',gt['actual']['native_context'],v,False)
            for label,points,counts in [('A_all',all_grid,debug['selected_counts']),('B_remove_Adjust',b,ba['counts']),
                                        ('C_Prune_only',c,ca['counts']),('D_redistribute',d,dd['selected_counts'])]:
                result=measure(points,folder/label,v)
                row=dict(source=str(source),voxel=v,method=label,counts=counts,
                         actual_operations=sum(counts.values()),original_grid_points=len(grid),
                         baseline_bits=gt['actual']['bits'],bits=result['actual']['bits'],
                         Actual_C=100*(result['actual']['bits']/gt['actual']['bits']-1),
                         d1_psnr=result['d1_psnr'],d2_psnr=result['d2_psnr'],
                         d1_delta=result['d1_psnr']-gt['d1_psnr'],d2_delta=result['d2_psnr']-gt['d2_psnr'],
                         codec_seconds=result['actual']['seconds'])
                rows.append(row)
                path=folder/label/'row.json'
                if not path.exists():save_json(path,row)
                print(row,flush=True)
        save_json(out/'completed.json',dict(rows=rows,checkpoint=str(DEFAULT_CHECKPOINT),AE=0,SR=2,
            scope='training frame limited ablation; not a BD curve or Test tuning; actual edit budgets recorded'))
    finally:codec.close()


if __name__=='__main__':main()
