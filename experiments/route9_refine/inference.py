"""未知入力に対するNetwork単独推論。品質測定・候補RDOは行わない。"""
import argparse
import json
import time
from pathlib import Path
import torch
from models.route9.policy import EditingPolicy
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.fast_worker import FastWorker
from experiments.route9.sampling import choose as old_choose
from utils.bdrate.io import save_json,sha256
from .policy import SplitPolicy
from .rollout import choose


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--voxel-size',type=float,required=True);p.add_argument('--peak',type=float,default=1023.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);start=time.perf_counter()
    state=torch.load(a.checkpoint,map_location='cpu');config=state['refine_config'];legacy=state['refine_variant']=='legacy'
    model=EditingPolicy() if legacy else SplitPolicy(None,config['freeze_root'],config.get('candidate_mode')=='coverage')
    model.load_state_dict(state['model']);model.eval()
    e=entry(a.input,'custom',a.input.parent.name,'inference',a.peak);e['voxels']=[a.voxel_size]
    record=dict(entry=e,folder=str(a.output/'observations'),reuse=None)
    frame=Frame(record['folder'],e,evaluate_quality=False)
    try:frame.inputs(a.voxel_size)
    finally:frame.close()
    contract=state.get('native_contract')
    if contract is None:contract=json.loads((a.checkpoint.parents[2]/'native_contract.json').read_text())
    sig=contract['signature']
    worker=FastWorker(a.output/'native',sig['backend'],sig['threads'])
    if worker.contract!=contract['contract']:worker.close();raise ValueError('Native条件が訓練時と不一致')
    env=FastEnvironment(a.output/'actual',record,worker,quality=False)
    audits=[];used=0;settings=dict(temperature=2.,epsilon=.1,count_width=.02)
    try:
        env.prepare(a.voxel_size)
        for phase in range(config['max_decisions']):
            with torch.no_grad():
                function=old_choose if legacy else choose
                action,_,audit=function(model,env,phase,config,settings,config['structural_budget']-used,True)
            _,done=env.transition(action,root=phase==0)
            if env.invalid and config.get('candidate_mode') not in ('amount','coverage'):
                raise RuntimeError('合法な整数X0編集を実現できなかった')
            if action['family'] in ('Add','Prune','Swap','FineAdd','FinePrune'):used+=sum(env.last_operations.values())
            audits.append(dict(audit,operations=env.last_operations,invalid=env.invalid))
            if done:break
        save_json(a.output/'result.json',dict(checkpoint_sha256=sha256(a.checkpoint),actions=audits,
            result=env.current,decoder_inputs=env.current['actual']['streams'],quality_used_for_selection=False,
            Teacher_search=False,seconds=time.perf_counter()-start,Actual_calls=env.actual_calls))
    finally:env.close();worker.close()


if __name__=='__main__':main()
