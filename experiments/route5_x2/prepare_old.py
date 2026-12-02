"""固定済みTest条件で旧Route4のCPU推論だけ事前計算する。選定・学習はしない。"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.utils.training.route5_x2_training import default_split
from utils.bdrate.io import save_json,sha256
from utils.bdrate.grid_route import network_output
from utils.bdrate.runner import _network_output


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    metadata=json.loads(Path('/data/maejima/log/20261129/MyNetwork_test_BDrate/SparsePCGC/015259_fb164f1b/summary.json').read_text())['metadata']['config']
    settings=SimpleNamespace(**metadata);settings.network_extra_args=['--cpu','--sparsepcgc_device','cpu']
    checkpoint=Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth');rows=[]
    for i,source in enumerate(default_split()['test']):
        for voxel in (1.,1.5,2.):
            folder=root/('%02d_v%s'%(i,voxel))
            path=network_output(settings,Path(source),folder,str(checkpoint),dict(voxel_size=voxel,scale_ae=0,scale_sr=2),_network_output)
            row=dict(source=source,source_sha256=sha256(source),voxel_size=voxel,checkpoint_sha256=sha256(checkpoint),path=str(path),output_sha256=sha256(path),device='CPU')
            rows.append(row);print('PREPARED',Path(source).stem,voxel,flush=True)
    save_json(root/'manifest.json',rows)


if __name__=='__main__':main()
