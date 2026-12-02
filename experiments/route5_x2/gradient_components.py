"""保存済みon-policy軌跡のscoreを分解する。Actual再評価・重み更新は行わない。"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.utils.training.route5_x2_training import fresh
from models.utils.training.route5_x2_runtime import FrameStore,load_state
from models.utils.training.route5_learning import gradient_stats
from models.utils.pointcloud.route5_x2_actions import synthesize
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import save_json,write_geometry,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--steps',type=int,nargs='+',default=[3,10])
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    root=args.output;metadata=json.loads((args.run/'config.json').read_text());results=[]
    for step in args.steps:
        folder=root/str(step);folder.mkdir();path=args.run/('checkpoint_%06d.pth'%(step-1))
        d=torch.load(path,map_location='cpu');model,learner,generator=fresh(d['config']);load_state(path,model,learner,generator)
        teacher=json.loads((args.run/('step_%06d'%step)/'update.json').read_text());record=teacher['views'][0]
        codec=SimpleNamespace(fingerprint=d['config']['native_weights'],settings=default_settings())
        store=FrameStore(folder/'frames',model,codec,[args.run/'frames']+[Path(p)for p in metadata['arguments']['route5_reuse_frames']])
        frame=store.get(record['source']);encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
        seed=int(torch.randint(0,2**31-1,(1,),generator=generator))
        action=model.act_x2(encoded,frame['universe'],generator,seed,d['config']['max_ratio'],trace_scores=True)
        points,ops=synthesize(frame['universe'],action['events'],action['selected'],action['budget']);mine=folder/'MINE.ply';write_geometry(mine,np.unique(points.numpy(),axis=0))
        if sha256(mine)!=record['MINE_input_sha256']or ops!=record['operations']or float(action['log_probability'].detach())!=record['log_probability']:
            raise ValueError('記録済みon-policy軌跡を再現できない')
        parameters=list(model.named_parameters());parts={**action['score_components'],'total':action['log_probability']};vectors={};statistics={}
        signal=teacher['learning']['rate_signal']+teacher['learning']['CD_signal'];scale=min(1.,d['config']['clip']/max(teacher['learning']['raw_L2'],1e-12))
        for part,score in parts.items():
            grads=torch.autograd.grad(score,[p for _,p in parameters],retain_graph=True,allow_unused=True)
            grads=[torch.zeros_like(p)if g is None else g for (_,p),g in zip(parameters,grads)]
            vectors[part]=torch.cat([g.flatten()for g in grads]).detach().numpy()
            statistics[part]={role:dict(before_clip=gradient_stats([g*signal for (name,p),g in zip(parameters,grads)if name.startswith(role+'.')]),
                after_joint_clip=gradient_stats([g*signal*scale for (name,p),g in zip(parameters,grads)if name.startswith(role+'.')]))for role in ('encoder','policy')}
        cosine={a+'__'+b:float(np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-30))for a,x in vectors.items()for b,y in vectors.items()if a<b}
        measured=float(np.linalg.norm(vectors['total']*signal))
        if not np.isclose(measured,teacher['learning']['raw_L2'],rtol=2e-6):raise ValueError('記録済み全勾配ノルムと不一致')
        results.append(dict(step=step,rate=record['rate_percent'],CD=record['CD'],decisions=action['decisions'],
            exact_trajectory_reproduced=True,raw_L2_reproduced=measured,component_statistics=statistics,cosine=cosine,
            budget_probabilities=action['budget_probabilities'],new_Actual_encodes=0,new_optimizer_updates=0))
        mine.unlink();print('GRADIENT COMPONENTS',step,measured,flush=True)
    save_json(root/'components.json',results)


if __name__=='__main__':main()
