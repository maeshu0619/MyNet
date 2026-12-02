"""訓練frameの改善gateを守り、採否と固定Validationを明示する。"""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_spatial_policy import SpatialBundlePolicy
from models.utils.training.route5_bundle_runtime import BundleLearner
from models.utils.training.route5_spatial_training import save_spatial
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--comparison',type=Path,required=True);p.add_argument('--ordered',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    while not(a.comparison/'completed.json').exists()or not(a.ordered/'completed.json').exists():time.sleep(5)
    root=a.output;root.mkdir(parents=True,exist_ok=False);result=json.loads((a.comparison/'completed.json').read_text())
    protocol=json.loads((a.comparison/'protocol.json').read_text());old=torch.load(protocol['checkpoint'],map_location='cpu')
    config=dict(old['config'],design='spatial-bundles',method='single',native_coverage=protocol.get('native_coverage',False),pool_size=8)
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    model=SpatialBundlePolicy();model.load_state_dict(old['model']);learner=BundleLearner(model,config)
    checkpoint=root/'transferred_initial_000000.pth';save_spatial(checkpoint,model,learner,torch.Generator().manual_seed(config['seed']),config,old['split'])
    command=[sys.executable,'-B','train.py','--test_route','5','--route5-design','spatial-bundles','--route5-mode',
        'train'if result['short_training_gate']else'validate','--route5-output',str(root/'evaluation'),
        '--route5-initial-checkpoint'if result['short_training_gate']else'--route5-checkpoint',protocol['checkpoint']if result['short_training_gate']else str(checkpoint),
        '--route5-steps','16','--route5-reuse-frames']+[str(Path('/data/maejima/log/20261202/route5_x2_run0%d/frames'%i))for i in(3,2,1)]
    if protocol.get('native_coverage',False):command.append('--route5-native-coverage')
    with(root/'stdout.txt').open('x')as log:
        run=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
    if run.returncode:raise RuntimeError('追加検証に失敗。新規出力stdout参照')
    save_json(root/'completed.json',dict(main_training_steps=16 if result['short_training_gate']else 0,
        reason='Actual/同品質の事前gateに従う。未改善なら初期重み転用モデルのValidationのみ。',
        checkpoint=str(checkpoint),trained_new_checkpoint=result['short_training_gate'],Test_used=False,extend_to512=False))


if __name__=='__main__':main()
