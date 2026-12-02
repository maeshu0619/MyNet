"""同じ重み/frame/実編集予算で、旧Bundle/配置条件付き/平均対照をActual比較。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_bundle_policy import BundleEditingPolicy
from models.modules.route5_spatial_policy import SpatialBundlePolicy
from models.utils.training.route5_bundle_runtime import BundleFrameStore,BundleLearner,evaluate_action
from models.utils.training.route5_spatial_training import SpatialFrameStore
from models.utils.training.route5_x2_training import default_split
from models.utils.loss.conditional_rd_metrics import measure
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.grid_route import quantize_original
from experiments.route5_x2.evaluate_rd import physical_stream
from experiments.route5_bundles.evaluate import matched_rate

REUSE=[Path('/data/maejima/log/20261202/route5_x2_run0%d/frames'%i)for i in(3,2,1)]


def fixed_allocation(model,encoded,universe,generator,budget,add):
    allocation=model.allocation(encoded,universe,generator)
    # 外部で固定した実験条件のlogpを方策のsampleとして更新しない。
    allocation.update(budget=budget,Add_quota=add,Prune_quota=budget-add,
        budget_score=allocation['budget_score']*0,composition_score=allocation['composition_score']*0)
    return allocation


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=int,default=128)
    p.add_argument('--checkpoint',type=Path,default=Path('/data/maejima/log/20261202/route5_bundle_train01/checkpoint_000064.pth'))
    p.add_argument('--native-coverage',action='store_true');p.add_argument('--reuse-baselines',type=Path);p.add_argument('--wait-for',type=Path)
    a=p.parse_args()
    if a.wait_for:
        while not a.wait_for.exists():time.sleep(5)
    root=a.output;root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    saved=torch.load(a.checkpoint,map_location='cpu');config=dict(saved['config'],pool_size=8,native_coverage=a.native_coverage)
    frames=default_split()['train'][:2];methods=('legacy','spatial','mean-control')
    save_json(root/'protocol.json',dict(checkpoint=str(a.checkpoint),checkpoint_sha256=sha256(a.checkpoint),frames=frames,methods=methods,
        budget=a.budget,Add_shares=[.125,1.],condition=dict(voxel_size=1.,AE=0,SR=2),seed=713,native_coverage=a.native_coverage,
        learning='固定quota条件付き位置gradientを各caseで一更新測定。その後重み/Adamをリセット。学習性能とは別。',
        gate='spatialがlegacyより平均Actual良好かつ両frameで負Rate/同品質D1,D2非悪化があれば、短期訓練へ。Testで設定を調整しない。'))
    normals=Path('/data/maejima/log/20261202/route5_bundle_evaluation01/normals')
    if normals.exists():shutil.copytree(normals,root/'normals')
    codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    old=BundleEditingPolicy();old.load_state_dict(saved['model']);spatial=SpatialBundlePolicy();spatial.load_state_dict(saved['model'])
    stores={'legacy':BundleFrameStore(root/'old_frames',old,codec,REUSE),'spatial':SpatialFrameStore(root/'new_frames',spatial,codec,REUSE)}
    results=[];baselines=[]
    def metric(source,reference,decoded,folder):
        folder.mkdir();return measure(None,dict(conditional_gt=source,output_dir=str(folder),conditional_settings=dict(
            rd_pc_error=config['pc_error'],rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),reference,decoded)
    try:
        for fi,source in enumerate(frames):
            folder=root/('frame_%d'%fi);folder.mkdir();frame=stores['legacy'].get(source);new_frame=stores['spatial'].get(source)
            for voxel in(1.,1.5,2.):
                target=folder/('GT_v%s'%voxel);target.mkdir()
                cache=a.reuse_baselines/('frame_%d'%fi)/('GT_v%s'%voxel)/'baseline.json'if a.reuse_baselines else None
                if cache is not None and cache.exists():
                    previous=json.loads(cache.read_text())
                    if previous['source']!=source or previous['bits']!=sum(Path(s).stat().st_size*8 for s in previous['streams']):raise ValueError('baseline再利用の不一致')
                    baselines.append(previous);save_json(target/'reused.json',dict(path=str(cache)));continue
                if voxel==1:actual=frame['actual']
                else:
                    grid=target/'grid.ply';write_geometry(grid,quantize_original(read_vertices(source)[0],voxel))
                    actual=codec.encode(grid,target/'codec',decode=True)
                physical=physical_stream(actual,voxel,target/'physical');q=metric(source,frame['reference'],physical['decoded_path'],target/'metric')
                baselines.append(dict(source=source,voxel_size=voxel,**physical,**q));save_json(target/'baseline.json',baselines[-1])
            for share in(.125,1.):
                for method in methods:
                    model=old if method=='legacy'else spatial;model.load_state_dict(saved['model']);model.mean_control=method=='mean-control'
                    current=frame if method=='legacy'else new_frame
                    case=folder/('%s_A%d'%(method,round(a.budget*share)));started=time.perf_counter()
                    generator=torch.Generator().manual_seed(713+fi);encoded=model.encoder(current['coordinates'],observation=current['observation'])
                    allocation=fixed_allocation(model,encoded,current['universe'],generator,a.budget,round(a.budget*share))
                    action=model.plan(encoded,current['bundle_catalogue'],generator,714+fi,allocation,.006,False,8,a.native_coverage)
                    record,actual=evaluate_action(current,action,encoded,codec,case,config,decode=True)
                    if record['operations']['realized_charge']!=a.budget:raise RuntimeError('同予算比較が成立しない')
                    q=metric(source,current['reference'],actual['decoded_path'],case/'metric')
                    base=[r for r in baselines if r['source']==source]
                    comparable=dict(bits=actual['bits'],**q)
                    # 各caseは同一初期重み/Adamからの一更新診断。次caseへ学習を持ち越さない。
                    learner=BundleLearner(model,config);gradients,unused=learner.update([action],[record],current['identity'],True)
                    result=dict(source=source,method=method,budget=a.budget,Add_quota=round(a.budget*share),record=record,quality=q,
                        matched_D1=matched_rate(comparable,base,'d1'),matched_D2=matched_rate(comparable,base,'d2'),
                        gradients=gradients,seconds=time.perf_counter()-started,Actual_encodes=1,
                        conditional_position_update_only=True,additional_parameters=0)
                    save_json(case/'comparison.json',result);results.append(result)
                    print('COMPARE',fi,share,method,record['rate_percent'],result['matched_D1'],result['matched_D2'],flush=True)
        old_mean=float(np.mean([r['record']['rate_percent']for r in results if r['method']=='legacy']))
        new_mean=float(np.mean([r['record']['rate_percent']for r in results if r['method']=='spatial']))
        good=[r for r in results if r['method']=='spatial'and r['record']['rate_percent']<0 and
            r['matched_D1']is not None and r['matched_D2']is not None and r['matched_D1']<=0 and r['matched_D2']<=0]
        gate=new_mean<old_mean and len({r['source']for r in good})==len(frames)
        save_json(root/'completed.json',dict(results=results,baselines=baselines,additional_Actual_encodes=codec.actual_calls,
            legacy_mean=old_mean,spatial_mean=new_mean,short_training_gate=gate,Test_used=False,BD_rate_measured=False,
            qualification='訓練frameの固定予算比較。未知frame/長期収束/BD-rateの合格とは扱わない。'))
    finally:codec.close()


if __name__=='__main__':main()
