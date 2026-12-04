"""露出済みTestの固定Prune100比較。Network/損失/既存成果物は変更しない。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from models.route6.model import configuration,load_model,forward,DEFAULT_CHECKPOINT
from models.route6.codec import Codec
from models.route6.runtime import VOXELS,METRIC
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.metrics import evaluate,parse_pc_error
from utils.bdrate.curves import bd_rate
from experiments.route4_frozen_rd.common import compose,canonical
from experiments.route6_diagnosis.structure import compare,saved_counts

PREVIOUS=Path('/data/maejima/log/independent_experiments/route6_final_20261203_18updates_checked')


def curves(base,mine):
    return {m:{method:bd_rate([r['bpp']for r in base],[r[m+'_psnr']for r in base],
        [r['bpp']for r in mine],[r[m+'_psnr']for r in mine],method=method)
        for method in ['akima','pchip']}for m in ['d1','d2']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true')
    cli=p.parse_args();out=cli.output.resolve();out.mkdir(exist_ok=cli.resume,parents=True)
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    previous={label:json.loads((PREVIOUS/(label+'.json')).read_text())for label in ['test_final','validation_final','validation_reference_all']}
    protocol=dict(role='fixed method comparison on already exposed Test, NOT new independent Test and NOT policy tuning',
        families=['Prune'],strength=1.,checkpoint=str(DEFAULT_CHECKPOINT),checkpoint_sha256=sha256(DEFAULT_CHECKPOINT),
        voxels=VOXELS,AE=0,SR=2,device='cpu',CPU_threads=8,source_result=str(PREVIOUS),
        Test=[c['source']for c in previous['test_final']['results']],Validation=[c['source']for c in previous['validation_final']['results']],
        method='frozen original Route1 full-plan -> legal original-priority Prune100 subset; no Amount redistribution')
    if (out/'protocol.json').exists():
        if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('再開条件が異なる')
    else:save_json(out/'protocol.json',protocol)
    if (out/'completed.json').exists():
        print('Fixed comparison already complete; no inference/Actual is repeated',flush=True)
        return
    snapshot=out/'source_snapshot/models/route6';snapshot.mkdir(parents=True,exist_ok=True)
    if not (snapshot/'codec.py').exists():shutil.copy2(ROOT/'models/route6/codec.py',snapshot/'codec.py')
    args=configuration(out/'model','cpu');args.route6_allow_adjust=True;args._global_train_step=0
    model=load_model(DEFAULT_CHECKPOINT,args,legacy=True)
    frozen={n:p.detach().clone()for n,p in model.state_dict().items()}
    worker=Codec(out/('worker_'+str(time.time_ns())),
        '/home/maejima/miniconda3/envs/sparsepcgc/bin/python','cpu',reuse=[PREVIOUS])
    summaries=[]
    try:
        for split in ['validation','test']:
            report=previous['validation_final'if split=='validation'else'test_final']
            for case in report['results']:
                source=Path(case['source']);base=case['baseline'];mine=[]
                for voxel in VOXELS:
                    folder=out/split/source.stem/str(voxel)
                    if (folder/'row.json').exists():mine.append(json.loads((folder/'row.json').read_text()));continue
                    folder.mkdir(parents=True,exist_ok=cli.resume);started=time.perf_counter()
                    baseline_folder=PREVIOUS/'frames'/source.stem/('v_'+str(voxel))
                    native=json.loads((baseline_folder/'codec/result.json').read_text())
                    if native['native_weight_sha256']!=worker.weights or native['CPU_threads']!=8 or native['device']!='cpu':
                        raise ValueError('旧GTのNative条件が一致しない')
                    expected=next(r for r in base if r['voxel_size']==voxel)
                    if expected['metric_binary_sha256']!=sha256(METRIC):raise ValueError('MPEG version変更')
                    normals=PREVIOUS/'frames'/source.stem/'normals.ply'
                    if expected['normals_sha256']!=sha256(normals):raise ValueError('GT法線変更')
                    context=folder/'GT_context.npz'
                    if not context.exists():shutil.copy2(native['native_context'],context)
                    grid=read_vertices(baseline_folder/'grid.ply')[0]
                    t=time.perf_counter()
                    with torch.no_grad():full,debug,_=forward(model,grid,baseline_folder/'grid.ply',context,voxel,False)
                    inference=time.perf_counter()-t
                    candidates=[dict(operation=str(c['operation']),
                        remove_coords=np.asarray(c['remove_coords'],dtype=np.int64).reshape(-1,3).tolist(),
                        add_coords=np.asarray(c['add_coords'],dtype=np.int64).reshape(-1,3).tolist(),original_index=i)
                        for i,c in enumerate(debug['single_plan_shadow_teacher']['candidates'])]
                    replay,_=compose(grid,candidates)
                    if not np.array_equal(canonical(full),canonical(replay)):raise RuntimeError('元全操作の再合成不一致')
                    if split=='validation':
                        saved=read_vertices(PREVIOUS/'validation_reference_all'/source.stem/str(voxel)/'MINE_grid.ply')[0]
                        if not np.array_equal(canonical(saved),canonical(full)):raise RuntimeError('元42.pth全操作の再現が保存済みCPU対照と不一致')
                    edited,audit=compose(grid,candidates,1.,('Prune',))
                    structure=compare(grid,edited)
                    if structure['Prune']!=audit['counts']['Prune']or structure['Add']:
                        raise RuntimeError('Prune100の合法集合差分不一致')
                    if not (folder/'plan.json').exists():save_json(folder/'plan.json',dict(candidates=candidates,prune_audit=audit,
                        full_replay_exact=True,original_class_not_legacy_route=True,original_network_args_legacy_route=False))
                    if not (folder/'MINE_grid.ply').exists():write_geometry(folder/'MINE_grid.ply',edited)
                    if (folder/'codec/result.json').exists():actual=json.loads((folder/'codec/result.json').read_text())
                    else:actual=worker.encode(folder/'MINE_grid.ply',folder/'codec',voxel)
                    if saved_counts(Path(actual['streams'][1]))!=[structure['N0_after'],structure['N1_after']]:
                        raise RuntimeError('保存N0/N1が集合計算と不一致')
                    metric=folder/'metric'
                    if (metric/'pc_error.stdout.txt').exists():quality=parse_pc_error((metric/'pc_error.stdout.txt').read_text())
                    else:
                        metric.mkdir(exist_ok=cli.resume)
                        quality=evaluate(PREVIOUS/'frames'/source.stem/'GT.ply',actual['decoded_path'],metric,METRIC,1023.,str(normals))
                    row=dict(source=str(source),voxel_size=voxel,method='42_Prune100',bits=actual['bits'],
                        bpp=actual['bits']/(expected['bits']/expected['bpp']),
                        **{k:quality[k]for k in ['d1_mse','d2_mse','d1_psnr','d2_psnr']},counts=audit['counts'],
                        Actual_C=100*(actual['bits']/expected['bits']-1),
                        D1_delta=quality['d1_psnr']-expected['d1_psnr'],D2_delta=quality['d2_psnr']-expected['d2_psnr'],
                        actual=actual,structure=structure,inference_seconds=inference,seconds=time.perf_counter()-started,
                        input_grid_sha256=sha256(folder/'MINE_grid.ply'),normals_sha256=sha256(normals))
                    save_json(folder/'row.json',row);mine.append(row)
                    print(split,source.stem,voxel,'C',row['Actual_C'],flush=True)
                result=dict(split=split,source=str(source),baseline=base,mine=mine,BD=curves(base,mine))
                summaries.append(result)
                if not (out/split/source.stem/'curve.json').exists():save_json(out/split/source.stem/'curve.json',result)
                print('BD',source.stem,{m:result['BD'][m]['akima']['bd_rate_percent']for m in ['d1','d2']},flush=True)
        if not all(torch.equal(v,model.state_dict()[n])for n,v in frozen.items()):raise RuntimeError('凍結NNが更新された')
        save_json(out/'completed.json',dict(results=summaries,model_unchanged=True,new_training=False,
            fresh_encodes=worker.fresh_encodes,cache_hits=worker.cache_hits))
    finally:worker.close()


if __name__=='__main__':main()
