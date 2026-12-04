"""学習済みCount Policyが提案する教師格子外のcountを実測し、新教師へ追加する。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.route7_distill.evaluate import Evaluator,proposals
from experiments.route7_distill.data import point_input
from experiments.route7_distill.train import restore
from models.route7.features import actions,action_features
from experiments.native_rd_search.pilot import load,score
from utils.bdrate.io import save_json,sha256


def improve(root,checkpoint):
    out=Path(root)/'stage2_data'
    if(out/'index.json').exists():return load(out/'index.json')
    out.mkdir(exist_ok=True);model,_=restore(checkpoint);rule=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
    evaluator=Evaluator(Path(root)/'actual_cache');records=[];entries=[];better=0
    try:
        # 4系列を一つずつ使用。教師と同じTrain8内に限定し、Validation/Testは更新教師へ入れない。
        for index in (0,2,4,6):
            parent=Path(root)/'teachers'/('train_%02d'%index);case=load(parent/'completed.json')['cases'][0]
            cloud=Path(case['source']).stem
            for v in (1.5,2.,3.):
                inp=point_input(parent,case,v);ranked=proposals(model,inp,rule['n0_ratios'],rule['n1_ratios'],True)
                original=actions(inp['n0'],inp['n1'],inp['n2'],rule['n0_ratios'],rule['n1_ratios'])
                oldcounts={(a['n0'],a['n1']) for a in original};new=[a for a in ranked if(a['n0'],a['n1']) not in oldcounts][:2]
                npz=Path(root)/'dataset'/('train_'+cloud+'_'+str(v)+'.npz');data=np.load(npz)
                extra_actions=[];extra_cost=[]
                for rank,a in enumerate(new):
                    folder=evaluator.output/cloud/str(v)/sha256(inp['prune']['actual']['streams'][0])[:16]/('%d_%d'%(a['n0'],a['n1']))
                    r=evaluator.realize(inp,a,case['baseline'],folder)
                    if r is None:
                        records.append(dict(cloud=cloud,voxel=v,action=a,status='X0_infeasible'));continue
                    cost=score(case['baseline'],r)[0]
                    if cost is None:
                        records.append(dict(cloud=cloud,voxel=v,action=a,status='outside_GT_RD_support'));continue
                    best=float(data['cost'][data['mask']].min());gain=best-cost
                    better+=int(gain>0)
                    records.append(dict(cloud=cloud,voxel=v,action=a,status='Actual',row=r,
                        teacher_best_RD_percent=best,new_RD_percent=cost,improvement_pp=gain))
                    extra_actions.append(a);extra_cost.append(cost)
                    print('STAGE2',cloud,v,'teacher',best,'new',cost,'gain_pp',gain,flush=True)
                if extra_actions:
                    dest=out/(cloud+'_'+str(v)+'.npz')
                    np.savez_compressed(dest,context=data['context'],actions=np.concatenate([data['actions'],action_features(extra_actions)]),
                        cost=np.concatenate([data['cost'],np.asarray(extra_cost,np.float32)]),mask=np.r_[data['mask'],np.ones(len(extra_cost),bool)])
                    entries.append(dict(npz=str(dest)))
        result=dict(entries=entries,records=records,new_encodes=evaluator.encodes,reused=evaluator.reused,
            strictly_better_than_best_teacher_candidates=better,proposals='Network score。教師格子外のfine count。',
            teacher_selection='Actualで再測定。過去行動の方策勾配は使用しない。')
        save_json(out/'index.json',result);return result
    finally:evaluator.close()
