"""配置条件付きBundleの明示実験CLI。旧Bundle訓練ループのStep/Validationを再利用。"""
import argparse
import json
from pathlib import Path
import random
import shutil
import numpy as np
import torch

from ...modules.route5_spatial_policy import SpatialBundlePolicy
from ..pointcloud.route5_spatial_bundles import SpatialCatalogue
from .route5_x2_runtime import FrameStore
from .route5_x2_training import default_split
from .route5_bundle_runtime import BundleLearner
from .route5_bundle_training import optimizer_step,validation
from utils.bdrate.io import save_json,sha256
from utils.bdrate.route5_x2_actual import X2ActualCodec
from utils.bdrate.route5_actual import default_settings,ROOT


class SpatialFrameStore(FrameStore):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.catalogues={}
    def get(self,source):
        frame=super().get(source);key=frame['identity']
        if key not in self.catalogues:self.catalogues[key]=SpatialCatalogue(frame['universe'],frame['observation'])
        frame['bundle_catalogue']=self.catalogues[key];return frame


def save_spatial(path,model,learner,generator,config,split):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema='route5_spatial_v1',model=model.state_dict(),optimizer=learner.optimizer.state_dict(),step=learner.step,
        baselines=learner.baselines,generator=generator.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),config=config,split=split),path)


def load_spatial(path,model,learner=None,generator=None):
    value=torch.load(path,map_location='cpu')
    if value['schema']!='route5_spatial_v1':raise ValueError('配置条件付きcheckpointではない。旧方式と混同しない')
    model.load_state_dict(value['model'],strict=True)
    if learner is not None:
        learner.optimizer.load_state_dict(value['optimizer']);learner.step=value['step'];learner.baselines=value['baselines']
        generator.set_state(value['generator']);torch.set_rng_state(value['torch_rng']);np.random.set_state(value['numpy_rng']);random.setstate(value['python_rng'])
    return value


def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--test_route',type=int,required=True)
    p.add_argument('--route5-design',choices=['spatial-bundles'],required=True);p.add_argument('--route5-mode',choices=['train','validate'],required=True)
    p.add_argument('--route5-output',type=Path,required=True);p.add_argument('--route5-steps',type=int,default=16)
    p.add_argument('--route5-method',choices=['single','conditional'],default='single');p.add_argument('--route5-checkpoint',type=Path)
    p.add_argument('--route5-resume',type=Path);p.add_argument('--route5-reuse-frames',type=Path,nargs='*',default=[])
    p.add_argument('--route5-initial-checkpoint',type=Path,help='明示的な重み転用のみ。旧optimizer/Replay/過去Planは使わない')
    p.add_argument('--route5-split',type=Path);p.add_argument('--route5-seed',type=int,default=42);p.add_argument('--route5-pool-size',type=int,default=8)
    p.add_argument('--route5-validation-every',type=int,default=8);p.add_argument('--route5-loop-candidates',type=int,default=0)
    p.add_argument('--route5-native-coverage',action='store_true',help='旧方式の確率帯被覆を再利用。gain教師/固定採択とは区別する')
    args=p.parse_args(argv)
    if args.test_route!=5 or not 1<=args.route5_steps<=128:p.error('明示Route5、1～128更新のみ')
    if args.route5_validation_every<1:p.error('品質監視間隔を正の更新数で指定')
    root=args.route5_output;root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    torch.manual_seed(args.route5_seed);np.random.seed(args.route5_seed);random.seed(args.route5_seed)
    model=SpatialBundlePolicy();generator=torch.Generator().manual_seed(args.route5_seed)
    config=dict(seed=args.route5_seed,lr=3e-4,w_rate=3.,w_cd=150.,clip=1.,max_ratio=.006,pool_size=args.route5_pool_size,
        native_coverage=args.route5_native_coverage,condition=dict(voxel_size=1.,AE=0,SR=2),design='spatial-bundles',method=args.route5_method,
        pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',
        native_weights={k:sha256(v)for k,v in default_settings().items()if k.endswith('checkpoint')})
    split=json.loads(args.route5_split.read_text())if args.route5_split else default_split()
    groups=[set(split[k])for k in('train','validation','test')]
    if any(groups[i]&groups[j]for i in range(3)for j in range(i)):raise ValueError('データ分割重複')
    learner=BundleLearner(model,config)
    if args.route5_initial_checkpoint:
        if args.route5_resume or args.route5_checkpoint:p.error('重み初期化と再開/評価checkpointを混在させない')
        initial=torch.load(args.route5_initial_checkpoint,map_location='cpu')
        if initial['config']['native_weights']!=config['native_weights']:raise ValueError('転用元Native重み不一致')
        model.load_state_dict(initial['model'],strict=True)
    if args.route5_resume:
        state=load_spatial(args.route5_resume,model,learner,generator)
        if state['config']!=config or state['split']!=split:raise ValueError('再開条件不一致')
    if args.route5_checkpoint:
        state=load_spatial(args.route5_checkpoint,model);config=state['config']
    if args.route5_mode=='validate'and not args.route5_checkpoint:p.error('validateにはcheckpointが必要')
    if learner.step+args.route5_steps>128:p.error('再開後も合計128更新まで')
    save_json(root/'config.json',dict(config=config,split=split,arguments=vars(args)))
    for source in ['models/modules/route5_spatial_policy.py','models/utils/pointcloud/route5_spatial_bundles.py','models/utils/training/route5_spatial_training.py']:
        target=root/'source_snapshot'/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/source,target)
    codec=X2ActualCodec(root/'worker','/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
    try:
        if codec.fingerprint!=config['native_weights']:raise ValueError('Native重み不一致')
        store=SpatialFrameStore(root/'frames',model,codec,args.route5_reuse_frames)
        if args.route5_mode=='validate':return validation(store,model,codec,root/'validation',config,split['validation'],args.route5_loop_candidates)
        initial=validation(store,model,codec,root/'validation_initial',config,split['validation'])
        best=initial['statistics']['greedy']['mean_objective'];best_path=root/('checkpoint_%06d.pth'%learner.step)
        save_spatial(best_path,model,learner,generator,config,split);history=[]
        with(root/'steps.jsonl').open('x')as log:
            for index in range(args.route5_steps):
                source=split['train'][learner.step%len(split['train'])]
                row,unused=optimizer_step(store.get(source),model,learner,generator,codec,root/('step_%06d'%(learner.step+1)),config,args.route5_method)
                log.write(json.dumps(row)+'\n');log.flush();path=root/('checkpoint_%06d.pth'%learner.step)
                save_spatial(path,model,learner,generator,config,split)
                print('SPATIAL_STEP',learner.step,[v['rate_percent']for v in row['views']],flush=True)
                if learner.step%args.route5_validation_every==0 or index==args.route5_steps-1:
                    result=validation(store,model,codec,root/('validation_%06d'%learner.step),config,split['validation'])
                    history.append(dict(step=learner.step,statistics=result['statistics']))
                    if result['statistics']['greedy']['mean_objective']<=best:best=result['statistics']['greedy']['mean_objective'];best_path=path
        save_json(root/'completed.json',dict(steps=learner.step,best_checkpoint=str(best_path),validation_history=history,
            performance_qualified=False,BD_rate_measured=False,extend_to512=False))
    finally:codec.close()


if __name__=='__main__':main()
