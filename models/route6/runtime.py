"""Route6の明示起動、Actual微調整、Validation固定後の9点Test。"""
import argparse
from collections import OrderedDict
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from utils.bdrate.grid_route import quantize_original
from utils.bdrate.io import read_vertices, write_geometry, save_json, sha256, _ply_module
from utils.bdrate.metrics import evaluate
from utils.bdrate.curves import bd_rate
from .codec import Codec
from .model import configuration, load_model, configure_finetuning, forward, DEFAULT_CHECKPOINT
from .geometry import GeometryReference
from .learning import Learner, objective, rd_slopes

VOXELS = [1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3., 4.]
DATA = Path('/data/maejima/data/ground/8i')
TRAIN = [DATA/'longdress/longdress_vox10_1056.ply', DATA/'loot/loot_vox10_1005.ply']
VALIDATION = [DATA/'longdress/longdress_vox10_1151.ply', DATA/'loot/loot_vox10_1100.ply']
# 旧予定の2frameに過去実験への露出が判明。初回Test前に各系列の後ろ8番目へ固定。
TEST = [DATA/'longdress/longdress_vox10_1343.ply', DATA/'loot/loot_vox10_1292.ply',
        DATA/'redandblack/redandblack_vox10_1742.ply', DATA/'soldier/soldier_vox10_0828.ply']
METRIC = '/data/maejima/log/mynet_tools/pc_error_v0.13.4_release'


class Experiment:
    def __init__(self, cli):
        self.cli = cli; self.root = cli.output.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.frames = {}; self.geometries = OrderedDict(); self.codec = None
        split = dict(train=list(map(str, TRAIN)), validation=list(map(str, VALIDATION)), test=list(map(str, TEST)))
        assert not set(TRAIN)&set(VALIDATION) and not set(TRAIN+VALIDATION)&set(TEST)
        for path in TRAIN+VALIDATION+TEST:
            if not path.is_file(): raise FileNotFoundError(path)
        self.split = split
        source_manifest=Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
        prior=json.loads(source_manifest.read_text())
        prior_frames={p for sequence in prior['sequences']for p in sequence['files']}
        if prior_frames & set(split['validation']+split['test']):
            raise ValueError('元42.pthの訓練frameとValidation/Testが重複')
        save_json(self.root/'source_model_split_audit.json',dict(manifest=str(source_manifest),
            manifest_sha256=sha256(source_manifest),training_frames=len(prior_frames),validation_overlap=[],test_overlap=[]))
        save_json(self.root/'protocol.json', dict(route=6, voxels=VOXELS, AE=0, SR=2, split=split,
            checkpoint=str(cli.checkpoint.resolve()), checkpoint_sha256=sha256(cli.checkpoint), seed=cli.seed,
            geometry=cli.geometry, geometry_weight=cli.geometry_weight, model_device=cli.device, codec_device=cli.codec_device,
            validation_selection='min max(mean D1 BD, mean D2 BD), initial and trained checkpoints; Test never selects',
            training_objective='Actual log-rate + training-GT local RD slope * decoded log-MSE ratio + edit geometry',
            new_Test_role='predeclared held-out frames; not unknown sequences; prior exposure must be audited separately',
            official_CTC=False, normals='Original GT Open3D KNN16 float32 + existing MST sign orientation'))
        self.args = configuration(self.root/'model', cli.device)
        self.args.route6_allow_adjust = cli.allow_adjust
        self.args.route6_redistribute_adjust = cli.redistribute_adjust
        self.args.route6_exploration = cli.exploration
        self.model = load_model(cli.checkpoint, self.args).to(cli.device)
        self.named = configure_finetuning(self.model)
        self.learner = Learner(self.model, self.named, cli.lr, cli.clip)
        if cli.resume: self.learner.resume(cli.resume)
        self.config = vars(cli).copy(); self.config = {k: str(v) if isinstance(v, Path) else v for k, v in self.config.items()}
        save_json(self.root/'effective_config.json', self.config)
        self.journal = (self.root/'steps.jsonl').open('x', buffering=1)
        self.learner.save(self.root/'initial.pth', self.config, split)
        import shutil
        files=list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*.json'))+[Path(__file__).resolve().parents[2]/'train.py']
        for file in files:
            destination=self.root/'source_snapshot'/file.relative_to(Path(__file__).resolve().parents[2])
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,destination)

    def native(self):
        if self.codec is None:
            self.codec = Codec(self.root/'native_worker', self.cli.sparse_python, self.cli.codec_device, self.cli.reuse_actual)
        return self.codec

    def frame(self, source):
        key = str(source)
        if key in self.frames: return self.frames[key]
        import open3d as o3d
        from experiments.route4_frozen_rd.normals import orient_signs
        folder = self.root/'frames'/source.stem; folder.mkdir(parents=True)
        xyz = read_vertices(source)[0]
        # GT由来の法線/参照座標だけ再利用する。学習特徴や以前の行動は移さない。
        previous=next((Path(r)/'frames'/source.stem for r in self.cli.reuse_actual
            if (Path(r)/'frames'/source.stem/'identity.json').exists()
            and json.loads((Path(r)/'frames'/source.stem/'identity.json').read_text())['sha256']==sha256(source)
            and sha256(Path(r)/'frames'/source.stem/'normals.ply')==json.loads((Path(r)/'frames'/source.stem/'identity.json').read_text())['normals_sha256']),None)
        if previous is not None:
            import shutil
            for name in ('GT.ply','normals.ply','identity.json'):shutil.copy2(previous/name,folder/name)
            _,vertices=read_vertices(folder/'normals.ply');normals=np.c_[vertices['nx'],vertices['ny'],vertices['nz']]
            data=dict(xyz=xyz,normals=normals,folder=folder,source=source,points={})
            self.frames[key]=data;return data
        cloud = o3d.geometry.PointCloud(); cloud.points = o3d.utility.Vector3dVector(xyz)
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
        normals, normal_audit = orient_signs(xyz, np.asarray(cloud.normals).astype(np.float32), 16)
        normals = normals.astype(np.float32)
        if not _ply_module().write_ply(str(folder/'normals.ply'), [xyz, normals], ['x','y','z','nx','ny','nz']):
            raise RuntimeError('GT法線の保存失敗')
        write_geometry(folder/'GT.ply', xyz)
        save_json(folder/'identity.json', dict(source=str(source), sha256=sha256(source), normals_sha256=sha256(folder/'normals.ply'),
                                              normals=normal_audit, point_count=len(xyz)))
        data = dict(xyz=xyz, normals=normals, folder=folder, source=source, points={})
        self.frames[key] = data
        return data

    def baseline(self, source, voxel):
        f = self.frame(source)
        if voxel in f['points']: return f['points'][voxel]
        folder = f['folder']/('v_'+str(voxel)); folder.mkdir()
        grid = quantize_original(f['xyz'], voxel); path = folder/'grid.ply'
        if np.array_equal(grid, f['xyz']): path.symlink_to(source)
        else: write_geometry(path, grid)
        # v=1のNetworkは元PLY byte identityを保持する。一方Native専用環境は
        # ASCII reader依存がないため、同じ座標/順序のbinaryをCodecだけに渡す。
        codec_path = folder/'codec_grid.ply'; write_geometry(codec_path, grid)
        result = self.native().encode(codec_path, folder/'codec', voxel=voxel, context=True)
        metric_folder = folder/'metric'; metric_folder.mkdir()
        quality = evaluate(f['folder']/'GT.ply', result['decoded_path'], metric_folder, METRIC, 1023., str(f['folder']/'normals.ply'))
        row = dict(voxel_size=voxel, bits=result['bits'], bpp=result['bits']/len(f['xyz']), **quality)
        b = dict(grid=grid, path=path, actual=result, row=row)
        f['points'][voxel] = b; save_json(folder/'baseline.json', row)
        return b

    def geometry(self, source, voxel):
        key = (str(source), voxel)
        if key not in self.geometries:
            f = self.frame(source); b = self.baseline(source, voxel)
            self.geometries[key] = GeometryReference(f['xyz'], f['normals'], b['grid']*voxel)
        self.geometries.move_to_end(key)
        while len(self.geometries)>2: self.geometries.popitem(last=False)
        return self.geometries[key]

    def plan(self, source, voxel, folder, training=False):
        folder = Path(folder); folder.mkdir(parents=True)
        baseline = self.baseline(source, voxel)
        self.args._global_train_step = self.learner.step
        started = time.perf_counter()
        coords, debug, _ = forward(self.model, baseline['grid'], baseline['path'], baseline['actual']['native_context'], voxel, training)
        if not training:
            lp = debug.get('_joint_policy_log_prob')
            if lp is not None and lp.requires_grad: raise RuntimeError('推論で勾配graphが残っている')
        write_geometry(folder/'MINE_grid.ply', coords)
        physical = coords*voxel; write_geometry(folder/'MINE_physical.ply', physical)
        inference_seconds = time.perf_counter()-started
        if np.array_equal(np.unique(coords, axis=0), np.unique(baseline['grid'], axis=0)):
            actual = dict(baseline['actual'], reused_noop=True)
            quality = dict(baseline['row'])
        else:
            actual = self.native().encode(folder/'MINE_grid.ply', folder/'codec', voxel=voxel)
            metric_folder = folder/'metric'; metric_folder.mkdir()
            f = self.frame(source)
            quality = evaluate(f['folder']/'GT.ply', actual['decoded_path'], metric_folder, METRIC, 1023., str(f['folder']/'normals.ply'))
        counts = {k:int(v)for k,v in debug['selected_counts'].items()}
        if not self.args.route6_allow_adjust and counts['Adjust']:
            raise RuntimeError('Adjust mask違反')
        row = dict(voxel_size=voxel, bits=actual['bits'], bpp=actual['bits']/len(self.frame(source)['xyz']),
            **{k:quality[k]for k in ('d1_mse','d2_mse','d1_psnr','d2_psnr')}, counts=counts,
            Actual_C=100.*(actual['bits']/baseline['actual']['bits']-1.),
            D1_delta=quality['d1_psnr']-baseline['row']['d1_psnr'], D2_delta=quality['d2_psnr']-baseline['row']['d2_psnr'],
            inference_seconds=inference_seconds, actual=actual, source=str(source))
        # Tensorのlogpは保存用jsonへ変換しない。勾配付きのまま呼出元へ返す。
        save_json(folder/'measurement.json', row)
        if not training:
            print('Route6 evaluation', source.stem, 'v='+str(voxel), 'C='+str(row['Actual_C']), flush=True)
        return row, debug, physical

    def validate(self, checkpoint, label, sources=VALIDATION):
        # Actualによる候補探索はしない。各frame/量子化でgreedy1 Plan。
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.cli.device)['model'], strict=True)
        results=[]
        with torch.no_grad():
            for source in sources:
                base=[]; mine=[]
                for v in VOXELS:
                    base.append(self.baseline(source,v)['row'])
                    row,_,_=self.plan(source,v,self.root/label/source.stem/str(v),False);mine.append(row)
                values={m:{method:bd_rate([r['bpp']for r in base],[r[m+'_psnr']for r in base],
                    [r['bpp']for r in mine],[r[m+'_psnr']for r in mine],method=method)
                    for method in ('akima','pchip')}for m in ('d1','d2')}
                results.append(dict(source=str(source), baseline=base, mine=mine, BD=values))
        average={m:float(np.mean([r['BD'][m]['akima']['bd_rate_percent']for r in results]))
                 if all(r['BD'][m]['akima']['status']=='ok'for r in results) else None for m in ('d1','d2')}
        output=dict(checkpoint=str(checkpoint), results=results, average=average, new_training=False)
        save_json(self.root/(label+'.json'),output)
        print(label, average, flush=True)
        return output

    def run(self):
        initial = self.validate(self.root/'initial.pth','validation_initial')
        training_curves={str(s):[self.baseline(s,v)['row']for v in VOXELS]for s in TRAIN}
        slopes={s:rd_slopes(r)for s,r in training_curves.items()}
        offset=self.learner.step
        for local_index in range(self.cli.steps):
            index=offset+local_index
            source=TRAIN[(index//len(VOXELS))%len(TRAIN)];v=VOXELS[index%len(VOXELS)];folder=self.root/'training'/('%06d'%(index+1))
            started=time.perf_counter();row,debug,physical=self.plan(source,v,folder,True)
            ref=self.geometry(source,v);geometry=ref.full(physical);incremental=ref.d1(physical)
            if abs(geometry['d1_mse']-incremental['d1_mse'])>1e-10:
                raise RuntimeError('D1差分計算が全点法と一致しない')
            baseline_geometry=ref.full(self.baseline(source,v)['grid']*v)
            if geometry['D2_requires_native'] or baseline_geometry['D2_requires_native']:
                # 同距離点数がNative上限で曖昧ならMPEGの全点評価へ戻す。
                f=self.frame(source);metric_folder=folder/'edited_geometry_native';metric_folder.mkdir()
                geometry.update(evaluate(f['folder']/'GT.ply',folder/'MINE_physical.ply',metric_folder,METRIC,1023.,str(f['folder']/'normals.ply')))
                metric_folder=folder/'baseline_geometry_native';metric_folder.mkdir()
                path=folder/'baseline_physical.ply';write_geometry(path,self.baseline(source,v)['grid']*v)
                baseline_geometry.update(evaluate(f['folder']/'GT.ply',path,metric_folder,METRIC,1023.,str(f['folder']/'normals.ply')))
            if self.cli.geometry=='cd':
                penalty=max(geometry['CD']-baseline_geometry['CD'],0.)/v**2
            else:
                penalty=np.mean([max(geometry[m+'_mse']-baseline_geometry[m+'_mse'],0.)for m in ('d1','d2')])/v**2
            base=self.baseline(source,v)['row'];cost=objective(row['bits'],base['bits'],row,base,
                {m:slopes[str(source)][m][v]for m in ('d1','d2')},penalty,self.cli.geometry_weight)
            learning=self.learner.update(debug,cost,(str(source),v))
            record=dict(step=self.learner.step,source=str(source),voxel=v,measurement=row,cost=cost,geometry=geometry,
                        incremental_D1=incremental,learning=learning,seconds=time.perf_counter()-started)
            self.journal.write(json.dumps(record)+'\n');save_json(folder/'update.json',record)
            print('Route6',self.learner.step,'voxel',v,'Actual_C',cost['Actual_C'],'cost',cost['total'],'seconds',record['seconds'],flush=True)
        checkpoint=self.root/('step_%06d.pth'%self.learner.step);self.learner.save(checkpoint,self.config,self.split)
        final=self.validate(checkpoint,'validation_final')
        # 元Route1/4相当の全操作を同じCPU条件・9点で対照評価する。
        # 検証済み独立複製の条件残差ゼロ・Adjust有効で、元の実行Planを再現する。
        old_adjust=self.args.route6_allow_adjust
        self.args.route6_allow_adjust=True
        self.validate(self.root/'initial.pth','validation_reference_all')
        self.args.route6_allow_adjust=old_adjust
        def score(r): return max(r['average'].values())if all(v is not None for v in r['average'].values())else float('inf')
        best=final if score(final)<score(initial)else initial
        save_json(self.root/'selection.json',dict(checkpoint=best['checkpoint'],initial=initial['average'],final=final['average'],
            selection='Validation only; lower worst D1/D2 mean BD; initial checkpoint is a rollback candidate',
            performance_target_met_on_Validation=all(v is not None and v<=-5. for v in best['average'].values())))
        if self.cli.run_test:
            save_json(self.root/'test_started.json',dict(selected_checkpoint=best['checkpoint'],selection_sha256=sha256(self.root/'selection.json'),
                fixed_voxels=VOXELS,settings_changed_after_start=False))
            result=self.validate(Path(best['checkpoint']),'test_final',TEST)
            save_json(self.root/'acceptance.json',dict(D1_D2_BD_minus5=all(v is not None and v<=-5. for v in result['average'].values()),
                BD=result['average'],checkpoint=best['checkpoint'],all_nine_points_required=True))
        self.export()

    def export(self):
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        tables=[];summaries=[]
        for name in ['validation_initial','validation_final','validation_reference_all','test_final',
                     'inference_validation','inference_test']:
            path=self.root/(name+'.json')
            if not path.exists():continue
            report=json.loads(path.read_text())
            for case in report['results']:
                for side in ['baseline','mine']:
                    for r in case[side]:tables.append(dict(stage=name,cloud=Path(case['source']).stem,side=side,
                        **{k:r.get(k)for k in ['voxel_size','bits','bpp','d1_psnr','d2_psnr','Actual_C','D1_delta','D2_delta']}))
                for m in ['d1','d2']:
                    for method,val in case['BD'][m].items():summaries.append(dict(stage=name,cloud=Path(case['source']).stem,metric=m,interpolation=method,**val))
        with pd.ExcelWriter(self.root/'results.xlsx',engine='openpyxl')as writer:
            pd.DataFrame(tables).to_excel(writer,sheet_name='Actual RD points',index=False)
            summary_frame=pd.DataFrame(summaries)
            for column in summary_frame:
                if summary_frame[column].map(lambda x:isinstance(x,(list,dict))).any():
                    summary_frame[column]=summary_frame[column].map(lambda x:json.dumps(x)if isinstance(x,(list,dict))else x)
            summary_frame.to_excel(writer,sheet_name='BD results',index=False)
        records=[json.loads(s)for s in (self.root/'steps.jsonl').read_text().splitlines()]
        if records:
            fig,axes=plt.subplots(3,1,figsize=(9,8),layout='constrained')
            axes[0].plot([r['cost']['Actual_C']for r in records]);axes[0].set_ylabel('Actual C (%)')
            axes[1].plot([r['cost']['decoded_quality_term']for r in records]);axes[1].set_ylabel('Decoded RD penalty')
            for k in ['Add','Prune','Adjust']:axes[2].plot([r['measurement']['counts'][k]for r in records],label=k)
            axes[2].legend();axes[2].set_xlabel('Optimizer step');fig.savefig(self.root/'training.png',dpi=160);plt.close(fig)

    def close(self):
        if self.codec is not None:self.codec.close()
        self.journal.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test_route',type=int,choices=[6],default=6)
    import datetime
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime('%Y%m%d_%H%M%S_%f')
    p.add_argument('--output',type=Path,default=Path('/data/maejima/log/route6')/stamp)
    p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    p.add_argument('--steps',type=int,default=18)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--clip',type=float,default=2.)
    p.add_argument('--geometry',choices=['d1d2','cd'],default='d1d2')
    p.add_argument('--geometry-weight',type=float,default=.5)
    p.add_argument('--exploration',type=float,default=.15)
    p.add_argument('--allow-adjust',action='store_true')
    p.add_argument('--redistribute-adjust',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--codec-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--sparse-python',default='/home/maejima/miniconda3/envs/sparsepcgc/bin/python')
    p.add_argument('--resume',type=Path)
    p.add_argument('--reuse-actual',type=Path,nargs='*',default=[])
    p.add_argument('--run-test',action='store_true')
    p.add_argument('--mode',choices=['train','evaluate'],default='train')
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--frozen-selection',type=Path)
    cli=p.parse_args()
    if cli.steps<1 or cli.lr<=0 or cli.clip<=0 or cli.geometry_weight<0 or not 0<cli.exploration<=1:
        p.error('学習回数/係数/探索範囲が不正')
    torch.set_num_threads(8);torch.manual_seed(cli.seed);np.random.seed(cli.seed);random.seed(cli.seed)
    run=Experiment(cli)
    try:
        if cli.mode=='evaluate':
            if cli.split=='test':
                if not cli.frozen_selection:p.error('Test推論にはValidationで固定した--frozen-selectionが必要')
                chosen=json.loads(cli.frozen_selection.read_text())
                if sha256(chosen['checkpoint'])!=sha256(cli.checkpoint):
                    raise ValueError('Validationで選定されたcheckpointと異なる')
            run.validate(run.root/'initial.pth','inference_'+cli.split,TEST if cli.split=='test'else VALIDATION)
            run.export()
        else:run.run()
    except BaseException as e:
        save_json(run.root/'FAILED.json',dict(type=type(e).__name__,message=str(e),success=False));raise
    finally:run.close()
