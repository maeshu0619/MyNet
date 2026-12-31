"""On-policy nine-condition measured BD objective. Invalid strict curves stop training."""
import torch
from experiments.route8.rd import curves
from experiments.route10.evaluation import pair
WIDTHS=(1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)
def measured(base,rows,alpha=.5):
 if len(base)!=9 or len(rows)!=9:raise ValueError('Exactly nine RD points required')
 if tuple(float(r['voxel_size']) for r in rows)!=WIDTHS or tuple(float(r['voxel_size']) for r in base)!=WIDTHS:raise ValueError('RD width/order mismatch')
 # A common rate scale cancels in BD; use physical bits to avoid edited-point denominators.
 c=curves([dict(r,bpp=r['bits']) for r in base],[dict(r,bpp=r['bits']) for r in rows]);a=pair(c,'akima');p=pair(c,'pchip')
 if a is None or p is None:raise ValueError('Strict BD invalid: retain all points; stop before update')
 return dict(d1=a[0],d2=a[1],j_bd=(1-alpha)*sum(a)/2+alpha*max(a),pchip=p,curves=c)
class CurveBatch:
 def __init__(self,model,baseline=0.):self.model=model;self.versions=tuple(p._version for p in model.parameters());self.rows=[];self.logp=[];self.aux=[];self.baseline=baseline
 def add(self,q,row,logp,aux):
  if tuple(p._version for p in self.model.parameters())!=self.versions:raise RuntimeError('Policy updated during RD curve collection')
  if q!=WIDTHS[len(self.rows)]:raise ValueError('Missing/reordered RD point')
  self.rows.append(dict(row,voxel_size=q));self.logp.append(logp);self.aux.append(aux)
 def loss(self,base):
  m=measured(base,self.rows)
  # Baseline supplied before this trajectory; no stale policy log probabilities.
  pg=(m['j_bd']-self.baseline)*torch.stack(self.logp).sum()
  return pg+torch.stack(self.aux).mean(),pg,m

def scorer_curve_loss(scorer,base,selected,points):
 """Counterfactual whole-curve BD teachers; no additional Codec calls.
 Invalid counterfactuals supply no regression target; selected curve validity is mandatory.
 """
 terms=[]
 for i,(anchor,options) in enumerate(points):
  keep=list(selected);keep[i]=dict(anchor,voxel_size=WIDTHS[i])
  try:k=measured(base,keep)
  except ValueError:continue
  for option,row in options:
   trial=list(selected);trial[i]=dict(row,voxel_size=WIDTHS[i])
   try:v=measured(base,trial)
   except ValueError:continue
   pred=scorer(option['features'],option['x'])
   target=pred.new_tensor([k['d1']-v['d1'],k['d2']-v['d2']])
   terms.append(torch.nn.functional.smooth_l1_loss(pred,target))
 return torch.stack(terms).mean() if terms else next(scorer.parameters()).sum()*0
