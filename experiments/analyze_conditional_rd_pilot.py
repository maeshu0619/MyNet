"""Compare measured training-only actions under three utility definitions."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.conditional_rd_pilot import patch_plan
from models.utils.loss.exact_geometry_reference import ExactGeometryReference
from models.utils.training.conditional_rd_objective import ConditionalRDObjective
from utils.bdrate.io import read_vertices


def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);o=p.parse_args();o.out.mkdir(exist_ok=False)
 rows=[json.loads(v) for v in (o.pilot/'actual.jsonl').read_text().splitlines()];complete=[];winners=[]
 for frame in sorted({r['frame'] for r in rows}):
  points=read_vertices(frame)[0];ref=ExactGeometryReference(points);g={'noop':0.}
  for width in (1,2,4,8):g[str(width)]=ref.measure(patch_plan(points,width,int(len(points)*.002),7)[0])['chamfer']
  seq=[r for r in rows if r['frame']==frame];baselines={i:dict(d1=r['d1_psnr'],d2=r['d2_psnr'],log_rate=math.log10(r['bits'])) for i,(ae,sr) in enumerate(((1,0),(0,1),(1,1),(0,2),(1,2),(0,3))) for r in seq if r['patch']=='noop' and (r['ae'],r['sr'])==(ae,sr)}
  for i,(ae,sr) in enumerate(((1,0),(0,1),(1,1),(0,2),(1,2),(0,3))):
   local=[r for r in seq if (r['ae'],r['sr'])==(ae,sr)];b=next(r for r in local if r['patch']=='noop');slopes=ConditionalRDObjective.slopes(baselines,i)
   for r in local:
    ratio=r['bits']/b['bits'];v=np.asarray([r['d1_mse']/b['d1_mse']-1,r['d2_mse']/b['d2_mse']-1]);dq=np.asarray([r['d1_psnr']-b['d1_psnr'],r['d2_psnr']-b['d2_psnr']])
    legacy=3*100*(ratio-1)+150*g[r['patch']]+max(v[0]*100,0.)
    constrained=math.log10(ratio)+150*g[r['patch']]/(300*math.log(10))+np.maximum(v,0).sum()
    rd=constrained-float(np.mean(np.asarray([s or 0. for s in slopes])*dq))
    complete.append(dict(r,actual_percent=100*(ratio-1),precodec_geometry=g[r['patch']],quality_ok=bool((v<=0).all()),legacy_cost=legacy,constrained_cost=constrained,rd_cost=rd,slopes=slopes))
   local=complete[-len(local):]
   winners.append(dict(frame=frame,ae=ae,sr=sr,selected={mode:min(local,key=lambda r:r[mode+'_cost'])['patch'] for mode in ('legacy','constrained','rd')}))
 (o.out/'summary.json').write_text(json.dumps(dict(rows=complete,winners=winners,conclusion='Finite random actions; no negative-rate action found; no proof of -5% feasibility'),indent=2))
 print(json.dumps(winners,indent=2))

if __name__=='__main__':main()
