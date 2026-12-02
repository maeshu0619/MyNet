"""保存済み一更新前後で同一trajectoryの確率を再計算。学習/Actual評価は行わない。"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import models.modules.route5_bundle_policy as policy_module
from models.modules.route5_bundle_policy import BundleEditingPolicy
from models.utils.training.route5_bundle_runtime import BundleFrameStore,load_checkpoint
from models.utils.pointcloud.route5_x2_actions import synthesize
from utils.bdrate.io import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--steps',type=int,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    metadata=json.loads((a.run/'config.json').read_text());results=[]
    for step in a.steps:
        row=json.loads((a.run/('step_%06d'%step)/'update.json').read_text());models=[];states=[]
        for number in(step-1,step):
            model=BundleEditingPolicy();states.append(load_checkpoint(a.run/('checkpoint_%06d.pth'%number),model));models.append(model)
        config=states[0]['config'];codec=SimpleNamespace(fingerprint=config['native_weights'],settings=dict(codec_device='cuda'))
        store=BundleFrameStore(a.output/('cache_%d'%step),models[0],codec,[a.run/'frames']+[Path(p)for p in metadata['arguments']['route5_reuse_frames']])
        frame=store.get(row['views'][0]['source']);trace=[];original=policy_module.categorical;actions=[]
        for stage,model in enumerate(models):
            generator=torch.Generator();generator.set_state(states[0]['generator']);position=[0]
            def categorical(logits,gen,greedy=False):
                sampled,unused,probabilities=original(logits,gen,greedy)
                if not stage:trace.append((sampled,len(logits)))
                index,size=trace[position[0]];position[0]+=1
                if len(logits)!=size:raise ValueError('再生候補集合の大きさが不一致')
                return index,logits.to('cpu',torch.float64).log_softmax(0)[index],probabilities
            with torch.no_grad(),patch.object(policy_module,'categorical',categorical):
                encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
                allocation=model.allocation(encoded,frame['universe'],generator,config['max_ratio']);sample=[]
                for view in row['views']:
                    seed=int(torch.randint(0,2**31-1,(1,),generator=generator))
                    action=model.plan(encoded,frame['bundle_catalogue'],generator,seed,allocation,config['max_ratio'],False,
                        config['pool_size'],config.get('native_coverage',False))
                    points,ops=synthesize(frame['universe'],action['events'],action['selected'],action['budget'])
                    if action['budget']!=view['requested_budget']or abs(float(action['log_probability'])-view['log_probability'])>1e-7 and not stage:
                        raise ValueError('保存trajectoryの再現不一致')
                    sample.append(dict(log_probability=float(action['log_probability']),factors={k:float(v)for k,v in action['score_components'].items()},
                        points=points.numpy(),operations={k:ops[k]for k in('Add','Prune','realized_charge')},Keep_probability=action['budget_probabilities'][0]))
            actions.append(sample)
        comparisons=[]
        baseline=states[0]['baselines'].get(frame['identity'],(0.,0.))
        for before,after,view in zip(actions[0],actions[1],row['views']):
            np.testing.assert_array_equal(before['points'],after['points'])
            comparisons.append(dict(Actual_Rate=view['rate_percent'],CD=view['CD'],objective=view['objective'],
                log_probability_before=before['log_probability'],log_probability_after=after['log_probability'],
                same_trajectory_likelihood_ratio=float(np.exp(after['log_probability']-before['log_probability'])),
                factor_log_probability_delta={k:after['factors'][k]-before['factors'][k]for k in before['factors']},
                Keep_before=before['Keep_probability'],Keep_after=after['Keep_probability'],operations=before['operations']))
        results.append(dict(step=step,source=frame['source'],method=row['method'],previous_frame_baseline=baseline,views=comparisons,
            note='同じ候補乱数と選択indexを固定し、保存済み更新前後の確率だけ再計算。新しいActual改善ではない。'))
    save_json(a.output/'replay.json',results);print(json.dumps(results,indent=2))


if __name__=='__main__':main()
