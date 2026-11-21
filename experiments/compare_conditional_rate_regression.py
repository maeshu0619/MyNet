"""CPU-only, frame-disjoint regression ablation using existing Actual teachers.

Fresh identical predictors, fixed batches and no Actual calls. This measures
regression generalization within training Replay, not Network/BD-rate quality.
"""
import argparse,copy,json,hashlib,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.modules.conditional_plan_value import ConditionalPlanValue


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=600)
    p.add_argument('--modes',nargs='+',default=['components','total_mse_002_head_fixed_wrapper'],
        choices=['components','total_huber','total_mse_002','total_huber_fixed_wrapper',
                 'total_mse_002_fixed_wrapper','total_mse_002_head','total_mse_002_head_fixed_wrapper'])
    a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2)
    saved=torch.load(a.checkpoint,map_location='cpu');replay=saved['conditional_value_trainer_state']['replay']
    rows=[];seen=set()
    for group in replay.recent+replay.history:
        for row in group:
            key=(row[2]['frame'],row[2]['condition'],row[2]['step'])
            if key not in seen:rows.append(row);seen.add(key)
    train=[r for r in rows if int(hashlib.sha256(r[2]['frame'].encode()).hexdigest(),16)%5]
    test=[r for r in rows if not int(hashlib.sha256(r[2]['frame'].encode()).hexdigest(),16)%5]
    assert set(r[2]['frame'] for r in train).isdisjoint(r[2]['frame'] for r in test)
    x,y=torch.cat([r[0] for r in train]),torch.cat([r[1] for r in train]);vx,vy=torch.cat([r[0] for r in test]),torch.cat([r[1] for r in test])
    out=dict(source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),train_rows=len(train),test_rows=len(test),
        train_frames=len(set(r[2]['frame'] for r in train)),test_frames=len(set(r[2]['frame'] for r in test)),
        updates=a.updates,modes=a.modes,seeds=[0,1],new_actual_calls=0,runs=[])
    for seed in (0,1):
        torch.manual_seed(seed);initial=ConditionalPlanValue().state_dict();rng=np.random.RandomState(seed)
        batches=[rng.randint(len(x),size=48) for _ in range(a.updates)]
        for mode in a.modes:
            m=ConditionalPlanValue();m.load_state_dict(initial);m.requires_grad_(True);o=torch.optim.Adam(m.parameters(),lr=3e-4);start=time.perf_counter()
            for indices in batches:
                xx,yy=x[indices],y[indices];pred=m.components(xx)
                if mode.endswith('fixed_wrapper'):
                    mask=torch.ones_like(pred);mask[:,2]=0.;pred=pred*mask
                state=torch.stack((yy[:,:3].sum(1),yy[:,3],yy[:,4].clamp_min(0)),1)
                loss=F.smooth_l1_loss(pred,yy[:,:5])+F.smooth_l1_loss(m.state_value(xx),state)
                if mode.startswith('total_huber'):loss=loss+F.smooth_l1_loss(pred[:,:3].sum(1),yy[:,:3].sum(1))
                if mode.startswith('total_mse_002'):
                    rate_pred=pred
                    if '_head' in mode:
                        h=m.net[:-1](xx).detach();rate_pred=m.net[-1](h)
                        mask=torch.ones_like(rate_pred);mask[:,1]=xx[:,-2]
                        if mode.endswith('fixed_wrapper'):mask[:,2]=0.
                        rate_pred=rate_pred*mask
                    loss=loss+.02*F.mse_loss(rate_pred[:,:3].sum(1),yy[:,:3].sum(1))
                o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);o.step()
            with torch.no_grad():
                pred=m.components(vx)
                if mode.endswith('fixed_wrapper'):pred[:,2]=0.
                q=pred[:,:3].sum(1).numpy();truth=vy[:,:3].sum(1).numpy()
            row=dict(seed=seed,mode=mode,mae=float(np.abs(q-truth).mean()),rmse=float(np.sqrt(np.mean((q-truth)**2))),
                bias=float((q-truth).mean()),correlation=float(np.corrcoef(q,truth)[0,1]),
                component_mae=(pred-vy[:,:5]).abs().mean(0).tolist(),seconds=time.perf_counter()-start)
            out['runs'].append(row);print(json.dumps(row),flush=True)
    (a.out/'summary.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
