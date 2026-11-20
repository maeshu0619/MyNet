"""Current Q on held-out ACTIONS of training GT; no model fitting or new codec calls."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.modules.conditional_plan_value import ConditionalPlanValue


def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--teachers',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);o=p.parse_args();o.out.mkdir(exist_ok=False)
 payload=torch.load(o.model,map_location='cpu');q=ConditionalPlanValue(include_d2=True);q.load_state_dict(payload['model']);q.eval();items=[]
 for path in o.teachers:
  bank=torch.load(path,map_location='cpu')['trainer']['replay']
  for c,entries in enumerate(bank.recent):
   for x,y,identity in entries:items.append((c,x,y,identity,str(path)))
 with torch.no_grad():prediction=q.components(torch.cat([v[1] for v in items])).numpy()
 output=[]
 for c in range(6):
  indices=[i for i,v in enumerate(items) if v[0]==c];pp=prediction[indices];tt=np.asarray([v[2][0,:5].numpy() for v in items if v[0]==c]);pred=pp[:,:3].sum(1);true=tt[:,:3].sum(1)
  pairs=[]
  for a,i in enumerate(indices):
   for b,j in enumerate(indices[:a]):
    if items[i][3]['frame']==items[j][3]['frame'] and abs(true[a]-true[b])>1e-9:pairs.append((pred[a]-pred[b])*(true[a]-true[b])>0)
  output.append(dict(condition=c,n=len(indices),rate_mae=float(np.abs(pred-true).mean()),rate_correlation=float(np.corrcoef(pred,true)[0,1]) if pred.std()>1e-8 and true.std()>1e-8 else None,sign_accuracy=float(((pred<0)==(true<0)).mean()),component_mae=np.abs(pp[:,:5]-tt).mean(0).tolist(),matched_pairs=len(pairs),matched_ranking=float(np.mean(pairs)) if pairs else None,d2_mae=None,d2_reason='Old action-audit teachers did not measure D2'))
 result=dict(model=str(o.model),data='Held-out actions on training GT, not independent-sequence generalization',new_actual_evaluations=0,new_parameter_updates=0,conditions=output,mean_rate_mae=float(np.mean([r['rate_mae'] for r in output])),limitation='Two GT frames, two sampled actions per condition/frame; old decoded D1 teacher is exact NN rather than rounded MPEG text')
 (o.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
