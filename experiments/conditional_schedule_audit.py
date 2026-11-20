"""Replay-only 1201-step control-flow audit; NOT 1201 Actual training steps."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.utils.training.compression_conditions import select_training_condition
from models.utils.training.conditional_progress import progress


def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--recorded',type=Path,required=True);p.add_argument('--out',type=Path,required=True);o=p.parse_args();o.out.mkdir(exist_ok=False)
 rows=[json.loads(x) for x in o.recorded.read_text().splitlines()]
 a=SimpleNamespace(_fixed_episode_steps=100,seed=0,sparsepcgc_native_bit_depth=10,
   conditional_adaptive_sampling=True,conditional_broad_observations=1200,conditional_refine_observations=3600,
   conditional_rd_mode='constrained',w_com=3.,cp_lambda_geom=150.,cp_tau_geom=0.,conditional_decoded_quality_weight=1.)
 t=progress(a);by={(r['condition']['scale_ae'],r['condition']['scale_sr']):r for r in rows};trace=[]
 for step in range(1201):
  c=select_training_condition(a,step);pair=(c['scale_ae'],c['scale_sr']);r=by[pair]
  index=((1,0),(0,1),(1,1),(0,2),(1,2),(0,3)).index(pair)
  a._current_input_file=r['frame'];a._autonomous_native_context_path='recorded_control_audit';a._global_train_step=step
  a._conditional_rd_result=r['rd_objective']
  action={'where_prefix_ids':{op:[] for op in ('Add','Prune','Adjust')}}
  t.observe(a,{'_joint_action':action},r['actual_percent'],r['precodec_geometry'],r['decoded_quality_penalty_percent'])
  # Explicit simulated success, never a main-network optimizer measurement.
  t.optimizer_updates[index]+=1
  if step in (0,599,600,601,1200):trace.append(dict(simulated_step=step,probabilities=t.distribution().tolist(),importance=a._conditional_importance_weight,simulated_updates=list(t.optimizer_updates)))
  assert np.isclose(t.distribution().sum(),1.) and min(t.distribution())>=1/12
 # Independently test the actual exposure-based broad/refine boundary.
 t.optimizer_updates[0]=1200;start=t.stage(0,a,True);t.optimizer_updates[0]=4800;end=t.stage(0,a,True)
 assert start['strength']==0. and end['strength']==.95
 payload=dict(mode='recorded_control_flow_only',new_actual_evaluations=0,new_main_optimizer_updates=0,
   recorded=str(o.recorded),trace=trace,broad_boundary=start,refine_boundary=end,
   limitation='This does not verify 600+ on-policy Actual steps or long-run convergence')
 (o.out/'summary.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
