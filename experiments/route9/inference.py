"""未知入力に対する学習方策の推論。候補品質・教師・Replayによる再選択はしない。"""
from pathlib import Path
import json
import time
import torch
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from utils.bdrate.io import save_json,sha256
from .data import Environment
from .learning import restore
from .sampling import choose


def infer(a):
    if a.input is None or a.checkpoint is None or a.output is None:raise ValueError('--input --checkpoint --outputを指定する')
    out=a.output.resolve()
    if out.exists():raise FileExistsError('既存推論結果を上書きしない')
    out.mkdir(parents=True);started=time.perf_counter()
    e=entry(a.input,'custom',a.input.parent.name,'inference',a.peak);e['voxels']=[a.voxel_size]
    record=dict(entry=e,folder=str(out/'observations'),reuse=None)
    frame=Frame(record['folder'],e,evaluate_quality=False)
    try:frame.inputs(a.voxel_size);initial_calls=frame.calls
    finally:frame.close()
    model,p=restore(a.checkpoint);config=p['config'];worker=None
    if config.get('execution','legacy') in ('fast','streaming'):
        from .fast_worker import FastWorker
        from .fast_environment import FastEnvironment
        saved=p.get('native_contract')
        sidecar=a.checkpoint.parent.parent.parent/'native_contract.json'
        if saved is None and sidecar.exists():saved=json.loads(sidecar.read_text())
        if saved is None:raise ValueError('新経路のNative実行条件がcheckpointに不足')
        sig=saved['signature'];memory=1024 if sig.get('sr_tiled') else 4096
        worker=FastWorker(out/'native',sig['backend'],sig['threads'],a.native_memory_mib or memory)
        if worker.contract!=saved['contract']:
            worker.close();raise ValueError('訓練時とNative実行条件が不一致。条件を黙って変更しない')
        env=FastEnvironment(out/'actual',record,worker,quality=False)
    else:env=Environment(out/'actual',record,quality=False)
    settings=dict(temperature=2.,epsilon=.1,count_width=.02)
    config=p['config'];audits=[];used=0
    try:
        env.prepare(a.voxel_size)
        for phase in range(config['max_decisions']):
            with torch.no_grad():action,_,audit=choose(model,env,phase,config,settings,config['structural_budget']-used,True)
            save_json(out/('decision_%d.json'%phase),audit)
            _,done=env.transition(action,root=phase==0)
            if action['family'] in ('Add','Prune','Swap','FineAdd','FinePrune'):used+=sum(env.last_operations.values())
            audits.append(dict(audit,operations=env.last_operations,invalid=env.invalid))
            if done:break
        save_json(out/'result.json',dict(checkpoint_sha256=sha256(a.checkpoint),entry=e,actions=audits,result=env.current,
            decoder_inputs=env.current['actual']['streams'],quality_used_for_selection=False,Teacher_search=False,
            initial_Actual_encodes=initial_calls,transition_Actual_encodes=env.actual_calls,end_to_end_seconds=time.perf_counter()-started))
    finally:
        env.close()
        if worker is not None:worker.close()
