"""採用基準を満たす試験モデルを、重みを変えず独立releaseへ保存する。"""
import argparse
import json
from pathlib import Path
import torch
from utils.bdrate.io import sha256,save_json
from experiments.route9.run import atomic_json


def package(root):
    selected=json.loads((root/'report/selected.json').read_text())
    if not selected.get('adoption_eligible'):
        print('No new model eligible; original retained');return
    source=Path(selected['checkpoint']);source_hash=sha256(source)
    output=root/'releases'/source_hash[:12];output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'checkpoint.pth'
    original=torch.load(source,map_location='cpu')
    if not checkpoint.exists():
        payload=dict(original)
        payload['native_contract']=json.loads((source.parents[2]/'native_contract.json').read_text())
        payload['codec_condition']=dict(codec='SparsePCGC',AE=0,SR=2,voxel_factors=[1,1.25,1.5,1.75,2,2.25,2.5,3,4])
        payload['release_provenance']=dict(source=str(source),source_sha256=source_hash,validation=selected,
                                           scope='fixed known Validation only; not independent Test')
        torch.save(payload,checkpoint)
    saved=torch.load(checkpoint,map_location='cpu')
    if not all(torch.equal(v,saved['model'][k]) for k,v in original['model'].items()):
        raise RuntimeError('releaseへの保存で重みが変化')
    result=dict(checkpoint=str(checkpoint),sha256=sha256(checkpoint),source_sha256=source_hash,
                weights_exact=True,validation=selected['score'],independent_Test=False)
    atomic_json(root/'report/released_model.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);package(parser.parse_args().root)
