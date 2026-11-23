"""Prove removing unused inference training-state paths changes no output."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    opt=parser.parse_args();root=opt.root
    import test_BDrate
    from utils.bdrate.runner import _network_output
    from utils.bdrate.io import read_vertices
    parent=root/'continued_20261123'
    checkpoint=root/'final_scaled/checkpoints/simple_route_v1/inference_step_00000060.pth'
    args=test_BDrate.parse_args(['--codec','SparsePCGC','--network-codec','SparsePCGC',
        '--network-dataset','8i','--checkpoint',str(checkpoint),'--input',str(parent/'bd_input/gt.ply'),
        '--normals',str(parent/'bd_input/normals.ply'),'--d1-d2','--resolution','1023',
        '--sparse-python','/home/maejima/miniconda3/envs/sparsepcgc/bin/python'])
    folder=parent/'inference_isolation'
    output=_network_output(args,parent/'bd_input/gt.ply',folder,str(checkpoint),
                           dict(scale_ae=1,scale_sr=0,voxel_size=1.))
    effective=json.loads((folder/'effective_args.json').read_text())
    rows=[json.loads(line) for line in (parent/'bd_evaluation/rd_points.jsonl').read_text().splitlines()]
    before=next(r for r in rows if r['series']=='MINE' and r['rate_index']==0)
    same=np.array_equal(read_vertices(output)[0],read_vertices(before['source_path'])[0])
    result=dict(output_points_exactly_equal=same,training_route=effective['training_route'],
        rd_bank=effective['conditional_rd_curve_root'],
        collect_training_curves=effective['_conditional_collect_training_curves'],
        simple_resume=effective['simple_resume'],
        checkpoint_audit=json.loads((folder/'checkpoint_audit.json').read_text()))
    with (parent/'inference_isolation_result.json').open('x') as handle:json.dump(result,handle,indent=2)
    assert same and result['training_route']==3 and result['rd_bank']==''
    assert not result['collect_training_curves'] and not result['simple_resume']
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
