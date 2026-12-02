"""凍結checkpointを独立点群・各量子化格子で評価する。3点はBD-rateと呼ばない。"""
import argparse
import json
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_x2_policy import X2EditingPolicy
from models.utils.training.route5_x2_runtime import FrameStore,evaluate_plan,load_state
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from models.utils.loss.conditional_rd_metrics import measure
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.grid_route import quantize_original,network_output
from utils.bdrate.runner import _network_output
from utils.bdrate.curves import bd_rate


def physical_stream(actual,voxel,folder):
    # Nativeが実復号した整数座標へ、伝送済みsideの逆変換だけを適用する。
    # 既存streamは変更せず、新しい評価用streamに尺度をserializeする。
    folder.mkdir();main=folder/'occupancy.bin';main.write_bytes(Path(actual['streams'][0]).read_bytes())
    side=folder/'geometry.side.bin';raw=Path(actual['streams'][1]).read_bytes();fmt='<8sBId3dIQ';n=struct.calcsize(fmt)
    header=list(struct.unpack(fmt,raw[:n]));header[3]=voxel
    side.write_bytes(struct.pack(fmt,*header)+raw[n:])
    unit=read_vertices(actual['decoded_path'])[0];decoded=folder/'decoded.ply';write_geometry(decoded,unit*voxel)
    bits=8*(main.stat().st_size+side.stat().st_size)
    if bits!=actual['bits']:raise ValueError('尺度伝送のstream長が不一致')
    stages=[]
    if actual.get('native_context'):
        with np.load(actual['native_context'])as z:stages=json.loads(str(z['sopa_stages']))
    return dict(streams=[str(main),str(side)],decoded_path=str(decoded),bits=bits,
        sopa_main_bits=actual['sopa_main_bits'],slne_side_bits=actual['slne_side_bits'],wrapper_bits=actual['wrapper_bits'],
        serialized_voxel_size=voxel,extra_bits=0,scale_field_bits_in_wrapper=64,
        native_context=actual.get('native_context'),SOPA_stage_statistics=stages,
        SOPA_integer_CDF_NLL=sum(s['integer_cdf_nll_bits']for s in stages)if stages else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--voxels',type=float,nargs='+',default=[1.,1.5,2.]);p.add_argument('--old-route4',action='store_true')
    p.add_argument('--old-plans',type=Path)
    p.add_argument('--metric-cache',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);root=args.output.resolve()
    completed=json.loads((args.run/'completed.json').read_text());checkpoint=Path(completed['best_checkpoint'])
    model=X2EditingPolicy();saved=load_state(checkpoint,model);config=saved['config'];model.eval();torch.set_num_threads(2)
    split=saved['split'];sources=split['validation']+split['test']
    save_json(root/'protocol.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),split=split,
        voxels=args.voxels,model_selection='Validationのみ。本実験でTestに合わせて再選択しない',
        psnr='Original GT, peak1023, Open3D KNN16推定法線、MPEG dropdups2',bpp_denominator='Original GT点数'))
    codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings(config['codec_device']))
    run_arguments=json.loads((args.run/'config.json').read_text())['arguments']
    reuse=[args.run/'frames']+[Path(p)for p in run_arguments.get('route5_reuse_frames',[])]
    store=FrameStore(root/'frames',model,codec,reuse);rows=[];checks=[]
    old_config=json.loads(Path('/data/maejima/log/20261129/MyNetwork_test_BDrate/SparsePCGC/015259_fb164f1b/summary.json').read_text())['metadata']['config']
    # 共有GPUのNative常駐領域との競合を避け、旧Networkの比較推論はCPUに限定する。
    old_args=SimpleNamespace(**old_config);old_args.network_extra_args=['--cpu','--sparsepcgc_device','cpu']
    old_checkpoint=Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth')
    old_plans=json.loads((args.old_plans/'manifest.json').read_text())if args.old_plans else[]
    try:
        with(root/'points.jsonl').open('x')as journal:
            for si,source in enumerate(sources):
                raw=read_vertices(source)[0];reference=ExactGeometryReference(raw);role='validation'if source in split['validation']else'test'
                for v in args.voxels:
                    folder=root/('%s_%02d_v%s'%(role,si,str(v)));folder.mkdir();grid=folder/'GT_grid.ply'
                    write_geometry(grid,quantize_original(raw,v));frame=store.get(source if v==1. else grid)
                    with torch.no_grad():
                        encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
                        _,record,mine=evaluate_plan(frame,model,encoded,codec,folder/'plan',torch.Generator().manual_seed(0),0,config,True,True,context=True)
                    results=[('GT',frame['actual']),('Route5',mine)]
                    if args.old_route4 and role=='test':
                        found=[r for r in old_plans if r['source']==source and r['voxel_size']==v]
                        if found:
                            r=found[0];physical=Path(r['path'])
                            if r['source_sha256']!=sha256(source)or r['checkpoint_sha256']!=sha256(old_checkpoint)or r['output_sha256']!=sha256(physical):raise ValueError('旧推論cacheの同一性が不一致')
                        else:
                            physical=network_output(old_args,Path(source),folder/'old_inference',str(old_checkpoint),
                                dict(voxel_size=v,scale_ae=0,scale_sr=2),_network_output)
                        old_grid=folder/'old_grid.ply';write_geometry(old_grid,np.rint(read_vertices(physical)[0]/v))
                        results.append(('Route4_42',codec.encode(old_grid,folder/'old_codec',decode=True,context=True)))
                    for label,actual in results:
                        physical=physical_stream(actual,v,folder/label);metric=folder/(label+'_metric');metric.mkdir()
                        q=measure(None,dict(conditional_gt=source,output_dir=str(metric),conditional_settings=dict(
                            rd_pc_error=config['pc_error'],rd_cache=str(args.metric_cache or(root/'normals')),resolution=1023.,rd_metric_threads=1)),reference,physical['decoded_path'])
                        row=dict(role=role,source=source,voxel_size=v,method=label,bpp=physical['bits']/len(raw),original_points=len(raw),
                            **physical,**q,operations=record['operations']if label=='Route5'else None,
                            policy_grid_CD=record['CD']if label=='Route5'else None,
                            policy_grid_CD_definition='編集前後のcodec整数格子上の二乗CD。復号品質は別のD1/D2列。')
                        rows.append(row);journal.write(json.dumps(row)+'\n');journal.flush()
                        if v!=1 and not checks:checks.append(physical)
                    print('RD',role,Path(source).stem,v,[(x['method'],x['bits'],x['sparsepcgc_decoded_d1_psnr'],x['sparsepcgc_decoded_d2_psnr'])for x in rows[-len(results):]],flush=True)
    finally:codec.close()
    # 自律decoderによる尺度sideの読取り確認。GT/Plan/Networkを入力しない。
    if checks:
        from experiments.route4_frozen_rd.runner import Study
        save_json(root/'protocol_decode.json',dict(note='下記protocolに同じNative重みfingerprintを追記した独立復号確認'))
        decode_root=root/'decode_check';decode_root.mkdir()
        settings=default_settings(config['codec_device'])
        save_json(decode_root/'protocol.json',dict(native_weights={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}))
        study=Study(decode_root,'decode_check')
        try:
            x=checks[0];decoded=study.native(dict(command='decode',main=x['streams'][0],side=x['streams'][1],folder=str(decode_root/'decoded')))
            a=np.unique(read_vertices(x['decoded_path'])[0],axis=0);b=np.unique(read_vertices(decoded['decoded_path'])[0],axis=0)
            if not np.array_equal(a,b):raise ValueError('伝送尺度からの独立復号が不一致')
            save_json(decode_root/'verified.json',dict(equal=True,points=len(a),decoder_inputs='重み+main+sideのみ'))
        finally:study.close()
    summaries=[]
    for source in sources:
        gt=sorted([r for r in rows if r['source']==source and r['method']=='GT'],key=lambda r:r['voxel_size'])
        for name in ('Route5','Route4_42'):
            mine=sorted([r for r in rows if r['source']==source and r['method']==name],key=lambda r:r['voxel_size'])
            if not mine:continue
            item=dict(source=source,method=name,condition_rate=[100*(b['bits']/a['bits']-1)for a,b in zip(gt,mine)],
                D1_delta=[b['sparsepcgc_decoded_d1_psnr']-a['sparsepcgc_decoded_d1_psnr']for a,b in zip(gt,mine)],
                D2_delta=[b['sparsepcgc_decoded_d2_psnr']-a['sparsepcgc_decoded_d2_psnr']for a,b in zip(gt,mine)])
            if len(gt)>=6:
                item['BD_rate']={metric:{method:bd_rate([r['bpp']for r in gt],[r['sparsepcgc_decoded_'+metric+'_psnr']for r in gt],
                    [r['bpp']for r in mine],[r['sparsepcgc_decoded_'+metric+'_psnr']for r in mine],method=method)for method in ('akima','pchip')}for metric in ('d1','d2')}
            else:item['BD_rate']='未測定：代表3条件の比較。全域BD-rateではない。'
            summaries.append(item)
    save_json(root/'summary.json',dict(rows=summaries,BD_rate_measured=len(args.voxels)>=6))


if __name__=='__main__':main()
