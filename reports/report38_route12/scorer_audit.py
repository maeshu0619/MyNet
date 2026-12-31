import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from experiments.route12.joint_storage import load_history
r=Path('/data/maejima/log/independent_experiments/report38_final_fast');cp=torch.load(r/'latest.pth',map_location='cpu');hist=load_history(r,cp['history_files']);points=[];errors=[]
for row in hist:
 for j,c in enumerate(row['candidate_details'],1):
  truth=[-100*(c['actual'][m]-row['first_'+m]) for m in ('d1_cost','d2_cost')]
  pred=c['predicted_gain'];points.append(dict(step=row['step'],id=c['id'],pred=pred,truth=truth,pred_accept=min(pred)>0,both_improve=min(truth)>0,selected=row['chosen']==c['id'],harmful=min(truth)<-1e-10,greedy_selected=row['selection']['exploit_index']==j,selection_deviates=row['selection']['deviated_from_greedy']))
  errors.extend([abs(x-y) for x,y in zip(pred,truth)])
result=dict(scope='four saved CPU update steps, pre-update predictions, not independent validation',candidates=len(points),axis_mae=float(np.mean(errors)) if errors else None,false_accepts=sum(p['selected'] and p['harmful'] for p in points),greedy_harmful=sum(p['greedy_selected'] and p['harmful'] for p in points),classifier_false_reject=sum(not p['pred_accept'] and p['both_improve'] for p in points),points=points)
Path('reports/report38_route12/scorer_audit.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='points'})
