"""GTのMPEG値や候補再選択なしで、自己探索Policyを未知入力へ適用する。"""
import argparse,time
from pathlib import Path
import torch
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route8.selfplay.environment import Environment
from experiments.route8.selfplay.learning import restore,choose
from experiments.route8.selfplay.actions import roots,proposals
from utils.bdrate.io import save_json,sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-size',type=float,required=True)
    p.add_argument('--peak',type=float,required=True);p.add_argument('--dataset',default='custom');a=p.parse_args()
    if a.output.exists():raise FileExistsError('新しいoutputを指定する')
    a.output.mkdir(parents=True);e=entry(a.input,a.dataset,a.input.parent.name,'inference',a.peak);e['voxels']=[a.voxel_size]
    record=dict(entry=e,folder=str(a.output/'observations'),reuse=None)
    base=Frame(record['folder'],e,evaluate_quality=False)
    try:base.inputs(a.voxel_size)
    finally:base.close()
    env=Environment(a.output/'actions',record,quality=False);model,cp=restore(a.checkpoint);decisions=[];started=time.perf_counter()
    try:
        env.prepare(a.voxel_size)
        for step in range(cp['config']['max_actions']):
            rows=roots(env.inp,getattr(model,'root_grid','novel')) if step==0 else proposals(env.points,env.inp,env.native)
            with torch.no_grad():a0,_,_,_,audit=choose(model,env.inp,e,rows,None if step==0 else env.points,env.native,True)
            # 実行する行動を、Native結果を得る前に保存する。
            save_json(a.output/('decision_%d.json'%step),dict(audit,checkpoint_sha256=sha256(a.checkpoint)))
            _,done=env.transition(a0,root=step==0);decisions.append(audit)
            if done:break
        save_json(a.output/'result.json',dict(entry=e,actions=decisions,result=env.current,quality_used_for_selection=False,
            teacher_search=False,Actual_transition_encodes=env.actual_calls,seconds=time.perf_counter()-started,
            decoder_inputs=env.current['actual']['streams']))
        print(env.current['bits'],env.current['actual']['streams'],flush=True)
    finally:env.close()

if __name__=='__main__':main()
