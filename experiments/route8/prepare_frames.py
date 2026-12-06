"""共通manifestからTeacherを生成する。訓練とTestの役割はmanifestで固定する。"""
import argparse,json
from pathlib import Path
import torch
from experiments.route8.frame import Frame
from models.route8.features import candidate_set
from experiments.route7_distill.train import restore
from utils.bdrate.io import save_json

def prepare(root,index):
    manifest=json.loads((root/'manifest.json').read_text());entry=manifest['records'][index]
    frame=Frame(root/'frames'/entry['id'],entry)
    source=Path(manifest['reused_R7_checkpoint']);selector,_=restore(source);torch.set_num_threads(2)
    try:
        result=frame.teacher(lambda v,inp:candidate_set(inp,selector,'coarse'))
        # 学習・Validation・推論と同じ候補集合を保存する。良否による候補除外はしない。
        for v in entry['voxels']:
            folder=frame.root/'unified'/str(v);folder.mkdir(parents=True,exist_ok=True)
            if(folder/'labels.json').exists():continue
            inp=frame.inputs(v);choices=candidate_set(inp,selector,'unified');rows=frame.direct(v,choices)
            save_json(folder/'labels.json',dict(choices=choices,rows=rows,mode='unified',
                refinement_generator_checkpoint=str(source),feature_labels_are_not_policy_inputs=True))
            print('UNIFIED8',entry['id'],v,len(rows),flush=True)
        if not(frame.root/'ready.json').exists():save_json(frame.root/'ready.json',dict(entry=entry,teacher=result,calls=frame.calls,complete=True))
    finally:frame.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    a=p.parse_args();prepare(a.root,a.index)
