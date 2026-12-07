"""MPEG品質・Teacher探索を使わず、保存された方策を未知入力に適用する。"""
import argparse
from pathlib import Path
import time
import torch
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from utils.bdrate.io import save_json, sha256
from .environment import Environment
from .learning import restore
from .policy import choose


def main():
    p=argparse.ArgumentParser()
    for key in ('checkpoint','input','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--voxel-size',type=float,required=True);p.add_argument('--peak',type=float,required=True)
    p.add_argument('--dataset',default='custom');a=p.parse_args()
    if a.output.exists():raise FileExistsError('既存出力は保護する。新しいoutputを指定する')
    if a.voxel_size<=0 or a.peak<=0:raise ValueError('voxel-sizeとpeakは正でなければならない')
    started=time.perf_counter();a.output.mkdir(parents=True)
    e=entry(a.input,a.dataset,a.input.parent.name,'inference',a.peak);e['voxels']=[a.voxel_size]
    record=dict(entry=e,folder=str(a.output/'observations'),reuse=None)
    frame=Frame(record['folder'],e,evaluate_quality=False)
    try:frame.inputs(a.voxel_size);initial_calls=frame.calls
    finally:frame.close()
    observation_seconds=time.perf_counter()-started
    env=Environment(a.output/'actual',record,quality=False);model,config=restore(a.checkpoint);audits=[]
    try:
        env.prepare(a.voxel_size)
        for phase in range(config['max_actions']):
            with torch.no_grad():action,_,audit=choose(model,env,phase,config,True)
            # 品質値を取得せず、実行前の行動を保存する。Actual結果による候補の再選択はない。
            save_json(a.output/('decision_%d.json'%phase),audit)
            _,done=env.transition(action,root=phase==0);audits.append(audit)
            if done:break
        save_json(a.output/'result.json',dict(entry=e,checkpoint_sha256=sha256(a.checkpoint),config=config,
            actions=audits,result=env.current,decoder_inputs=env.current['actual']['streams'],
            quality_used_for_selection=False,teacher_search=False,observation_seconds=observation_seconds,
            end_to_end_seconds=time.perf_counter()-started,initial_Actual_encodes=initial_calls,
            transition_Actual_encodes=env.actual_calls))
    finally:env.close()


if __name__=='__main__':main()
