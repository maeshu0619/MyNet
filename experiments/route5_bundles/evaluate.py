"""凍結Bundle方策と有限Encoder探索を別評価。品質はOriginal GTで実測する。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_bundle_policy import BundleEditingPolicy
from models.utils.training.route5_bundle_runtime import BundleFrameStore,load_checkpoint
from models.utils.training.route5_bundle_training import draw
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from models.utils.loss.conditional_rd_metrics import measure
from utils.bdrate.io import read_vertices,save_json,sha256
from utils.bdrate.grid_route import quantize_original
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.route5_actual import default_settings
from experiments.route5_x2.evaluate_rd import physical_stream

OLD=Path('/data/maejima/log/20261202/route5_x2_final/rd')


def matched_rate(row,baseline,metric):
    key='sparsepcgc_decoded_'+metric+'_psnr';points=sorted(baseline,key=lambda x:x[key]);q=row[key]
    x=np.array([r[key]for r in points]);y=np.log10([r['bits']for r in points])
    if np.any(np.diff(x)<=0)or np.any(np.diff(y)<=0):raise ValueError('非単調baselineを修正しない')
    if not x[0]<=q<=x[-1]:return None
    return float(100*(row['bits']/10**PchipInterpolator(x,y,extrapolate=False)(q)-1))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidates',type=int,default=4);args=p.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    summary_path=args.run/'completed.json'
    if not summary_path.exists():summary_path=args.run/'budget_summary.json'
    complete=json.loads(summary_path.read_text());checkpoint=Path(complete['best_checkpoint'])
    model=BundleEditingPolicy();saved=load_checkpoint(checkpoint,model);config=saved['config'];split=saved['split'];model.eval();torch.set_num_threads(2)
    normal_cache=Path('/data/maejima/log/20261202/route5_x2_metric_control/normals')
    if normal_cache.is_dir():shutil.copytree(normal_cache,root/'normals')
    archive=[json.loads(s)for s in(OLD/'points.jsonl').read_text().splitlines()]
    save_json(root/'protocol.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),split=split,candidates=args.candidates,
        selection='Keep+greedy+独立sampleの計k Model Planから3*ActualRate+150*編集grid_CD最小。復号PSNRは選択に使わない。',
        gate='Validation v1のD1/D2双方の同品質点診断が2系列以上で負、平均も双方-0.1%以下なら代表3条件へ拡張。Testで調整しない。',
        quality='Original GT、MPEG、peak1023、共通Open3D KNN16推定法線、dropdups2',selection_bits=0,
        decoder_inputs='選択したmain/sideとCodec重みのみ。NN、GT、候補番号、Planを送らない。'))
    codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    if codec.fingerprint!=config['native_weights']:raise ValueError('Native重みの不一致')
    metadata=json.loads((args.run/'config.json').read_text())['arguments']
    store=BundleFrameStore(root/'frames',model,codec,[OLD/'frames']+[Path(x)for x in metadata['route5_reuse_frames']])
    rows=[];comparisons=[]
    def evaluate(source,voxel,role):
        old_gt=next(r for r in archive if r['source']==source and r['voxel_size']==voxel and r['method']=='GT')
        raw=read_vertices(source)[0];reference=ExactGeometryReference(raw)
        observation=json.loads((Path(old_gt['native_context']).parent.parent/'frame.json').read_text())
        grid_source=source if voxel==1 else observation['source']
        if not np.array_equal(np.unique(read_vertices(grid_source)[0],axis=0),np.unique(quantize_original(raw,voxel),axis=0)):raise ValueError('再利用gridがOriginal GTの量子化と不一致')
        folder=root/('%s_%s_v%s'%(role,Path(source).stem,voxel));folder.mkdir();before=codec.actual_calls;started=time.perf_counter()
        frame=store.get(grid_source);prep=time.perf_counter()-started
        generator=torch.Generator().manual_seed(int(hashlib.sha256((sha256(source)+str(voxel)+':931').encode()).hexdigest()[:8],16))
        with torch.no_grad():
            encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
            unused,greedy,ga=draw(frame,model,encoded,codec,folder/'greedy_plan',config,generator,greedy=True,decode=True)
            choices=[dict(name='Keep',record=dict(objective=0.,CD=0.,rate_percent=0.,operations=dict(Add=0,Prune=0)),actual=frame['actual']),
                dict(name='greedy',record=greedy,actual=ga)]
            for j in range(args.candidates-1):
                unused,r,a=draw(frame,model,encoded,codec,folder/('sample_%d'%j),config,generator,decode=True)
                choices.append(dict(name='sample_%d'%j,record=r,actual=a))
            winner=min(choices,key=lambda c:c['record']['objective'])
        seconds=time.perf_counter()-started;selection=dict(source=source,voxel_size=voxel,role=role,winner=winner['name'],
            choices=[dict(name=c['name'],record=c['record'])for c in choices],new_Actual_encodes=codec.actual_calls-before,
            candidates_including_Keep=len(choices),seconds=seconds,preparation_seconds=prep,selection_bits=0)
        save_json(folder/'selection.json',selection);comparisons.append(selection)
        cases=[('GT',frame['actual'],None),('Bundle_greedy',ga,greedy),('Codec_in_loop',winner['actual'],winner['record'])]
        qualities={}
        for label,a,record in cases:
            physical=physical_stream(a,voxel,folder/label);identity=(a['decoded_path'],voxel)
            if identity not in qualities:
                metric=folder/(label+'_metric');metric.mkdir()
                qualities[identity]=measure(None,dict(conditional_gt=source,output_dir=str(metric),conditional_settings=dict(
                    rd_pc_error=config['pc_error'],rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),reference,physical['decoded_path'])
            row=dict(source=source,voxel_size=voxel,role=role,method=label,bpp=physical['bits']/len(raw),original_points=len(raw),
                **physical,**qualities[identity],operations=record['operations']if record else None,CD_grid=record['CD']if record else 0.)
            rows.append(row);journal.write(json.dumps(row)+'\n');journal.flush()
        print('EVALUATED',role,Path(source).stem,voxel,winner['name'],[(r['method'],r['bits'])for r in rows[-3:]],flush=True)
    try:
        with(root/'points.jsonl').open('x')as journal:
            for source in split['validation']:evaluate(source,1.,'validation')
            diagnoses=[]
            for source in split['validation']:
                candidate=next(r for r in rows if r['source']==source and r['method']=='Codec_in_loop')
                base=[r for r in archive if r['source']==source and r['method']=='GT']
                diagnoses.append(dict(source=source,D1=matched_rate(candidate,base,'d1'),D2=matched_rate(candidate,base,'d2')))
            good=[d for d in diagnoses if d['D1']is not None and d['D2']is not None and d['D1']<0 and d['D2']<0]
            expand=len(good)>=2 and all(np.mean([d[m]for d in diagnoses if d[m]is not None])<=-.1 for m in ('D1','D2'))
            save_json(root/'validation_gate.json',dict(expand_to_three=expand,matched_quality_point_diagnostic=diagnoses,
                note='3点baselineの補間診断。BD-rateではない。外挿しない。'))
            if expand:
                for source in split['validation']:
                    for voxel in(1.5,2.):evaluate(source,voxel,'validation')
            for source in split['test']:
                for voxel in([1.,1.5,2.]if expand else[1.]):evaluate(source,voxel,'test')
    finally:codec.close()
    # 代表1 streamを、GT/編集Plan/NNを渡さない独立decoderで再度復号する。
    from experiments.route4_frozen_rd.runner import Study
    check=root/'decode_check';check.mkdir();settings=default_settings()
    save_json(check/'protocol.json',dict(native_weights={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}))
    study=Study(check,'bundle_decode_check')
    try:
        choices=[r for r in rows if r['method']=='Codec_in_loop']
        chosen=next((r for r in choices if r['operations']['Add']+r['operations']['Prune']),choices[0])
        decoded=study.native(dict(command='decode',main=chosen['streams'][0],side=chosen['streams'][1],folder=str(check/'decoded')))
        original=np.unique(read_vertices(chosen['decoded_path'])[0],axis=0)
        repeated=np.unique(read_vertices(decoded['decoded_path'])[0],axis=0)
        if not np.array_equal(original,repeated):raise ValueError('独立decoderで復号座標集合が不一致')
        save_json(check/'verified.json',dict(equal=True,source=chosen['source'],points=len(original),operations=chosen['operations'],
            decoder_inputs='Codec重み+main+sideのみ。GT/NN/編集Plan/選択indexなし。'))
        # 学習中の最良sampleも既存streamだけ復号する。通常推論/Validationの成果とは混ぜない。
        training=[(step['step'],view,v)for line in(args.run/'steps.jsonl').read_text().splitlines()
            for step in [json.loads(line)]for view,v in enumerate(step['views'])if v['rate_percent']<0]
        if training:
            number,view,record=min(training,key=lambda x:x[2]['objective'])
            actual_path=args.run/('step_%06d'%number)/('view_%d'%view)/'codec/result.json'
            actual=json.loads(actual_path.read_text());target=check/'training_oracle';target.mkdir()
            training_decoded=study.native(dict(command='decode',main=actual['streams'][0],side=actual['streams'][1],folder=str(target/'decoded')))
            frame=store.get(record['source']);quality={}
            for name,decoded_path in [('GT',frame['actual']['decoded_path']),('sample',training_decoded['decoded_path'])]:
                metric=target/name;metric.mkdir()
                quality[name]=measure(None,dict(conditional_gt=record['source'],output_dir=str(metric),conditional_settings=dict(
                    rd_pc_error=config['pc_error'],rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),frame['reference'],decoded_path)
            save_json(target/'diagnostic.json',dict(step=number,source=record['source'],record=record,quality=quality,
                additional_Actual_encodes=0,additional_decodes=1,label='学習中有限sampleの事後的診断。greedy方策/未知Test性能ではない。'))
    finally:study.close()
    save_json(root/'completed.json',dict(RD_measurements=len(rows),representative_voxels=[1.,1.5,2.]if expand else[1.],
        full_BD_rate_measured=False,selection_records=comparisons,validation_gate=expand,independent_decoder_verified=True,
        performance_qualified=False,reason='9点BD-rateの性能目標は未確認。点診断をBD-rateとして報告しない。'))


if __name__=='__main__':main()
