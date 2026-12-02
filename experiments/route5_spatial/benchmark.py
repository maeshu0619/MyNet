"""同じGT/重み/予算のCPU推論時間。Actual/MPEG/勾配診断を含めない。"""
import argparse
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.route5_spatial.sr_diagnosis import cached_frame
from experiments.route5_spatial.compare import fixed_allocation
from models.modules.route5_bundle_policy import BundleEditingPolicy
from models.modules.route5_spatial_policy import SpatialBundlePolicy
from models.utils.pointcloud.route5_bundles import BundleCatalogue
from models.utils.pointcloud.route5_spatial_bundles import SpatialCatalogue
from models.utils.training.route5_x2_training import default_split
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);checkpoint=torch.load('/data/maejima/log/20261202/route5_bundle_train01/checkpoint_000064.pth',map_location='cpu')
    frame=cached_frame(default_split()['train'][0]);results=[]
    for label,cls in [('legacy',BundleEditingPolicy),('spatial',SpatialBundlePolicy)]:
        model=cls();model.load_state_dict(checkpoint['model']);model.eval()
        catalogue=BundleCatalogue(frame['universe'])if label=='legacy'else SpatialCatalogue(frame['universe'],frame['observation'])
        measurements=[]
        with torch.no_grad():
            for repeat in range(3):
                started=time.perf_counter();encoded=model.encoder(frame['coordinates'],observation=frame['observation']);encoder_seconds=time.perf_counter()-started
                gen=torch.Generator().manual_seed(713);allocation=fixed_allocation(model,encoded,frame['universe'],gen,128,16)
                started=time.perf_counter();action=model.plan(encoded,catalogue,gen,714,allocation,.006,False,8,False);plan_seconds=time.perf_counter()-started
                measurements.append(dict(encoder_seconds=encoder_seconds,proposal_policy_seconds=plan_seconds,decisions=action['decisions']))
        results.append(dict(method=label,parameters=sum(p.numel()for p in model.parameters()),encoder_parameters=sum(p.numel()for p in model.encoder.parameters()),
            policy_parameters=sum(p.numel()for p in model.policy.parameters()),module_instances=len(list(model.modules())),trainable_modules=['encoder','policy'],
            CPU_only=True,warm_measurements=measurements[1:],mean_encoder_seconds=float(np.mean([m['encoder_seconds']for m in measurements[1:]])),
            mean_policy_seconds=float(np.mean([m['proposal_policy_seconds']for m in measurements[1:]]))))
    save_json(a.output/'benchmark.json',dict(rows=results,CPU_HWM_combined_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        scope='Actual/MPEG/optimizerを含まないCPU推論。二回測定の記述値で、同時利用資源の影響を含む。'))


if __name__=='__main__':main()
