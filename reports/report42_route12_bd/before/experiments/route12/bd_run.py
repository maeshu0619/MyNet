"""Experimental measured-curve PG. Full formal qualification is still required."""
import argparse,copy,json,time,random,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
from .bd_objective import CurveBatch,WIDTHS
from .bd_observer import PruneWhere
from . import planning_input,first_planner,joint_trace
from .bd_point import _update
from .shared_policy import Models
from .joint_run import ORIGINAL,AnchorPreview
from .adaptive_actor import ContextActor
from experiments.route9_online.run import lock
from experiments.route9.run import atomic_json
from experiments.route10.monitor import save_csv
from utils.bdrate.io import json_safe

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--cpu-diagnostic',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--curves',type=int,default=1);p.add_argument('--series',default='loot');p.add_argument('--observer-stage',choices=['fixed','where'],default='where',help='Adapter/fuse stages are blocked pending causal-gradient regression');p.add_argument('--seed',type=int,default=247);p.add_argument('--budget',type=int,default=100);p.add_argument('--reuse-run',type=Path,action='append',default=[]);p.add_argument('--epsilon',type=float,default=.45);p.add_argument('--learn',choices=['joint','none'],default='joint');p.add_argument('--mode',choices=['train','evaluate'],default='train');p.add_argument('--output',type=Path);p.add_argument('--checkpoint',type=Path);a=p.parse_args(argv)
 if not 0<=a.epsilon<1 or a.curves<1:p.error('Invalid exploration/curve count')
 if a.checkpoint and a.mode!='evaluate':p.error('--checkpoint is evaluation-only')
 source_root=a.run_root.resolve()
 if a.mode=='evaluate':
  saved_config=json.loads((source_root/'config.json').read_text())
  if saved_config['cpu']!=a.cpu_diagnostic or saved_config['observer']!=a.observer_stage:p.error('Evaluation must preserve backend and observer architecture')
  if a.output is None:p.error('Evaluation requires a separate --output directory')
  root=a.output.resolve()
  if root.exists():p.error('Evaluation output must be new; do not overwrite training artifacts')
 else:root=source_root
 root.mkdir(parents=True,exist_ok=True)
 with lock(root):
  config=dict(schema='route12-bd-curve-v1',observer=a.observer_stage,seed=a.seed,series=a.series,cpu=a.cpu_diagnostic,epsilon=a.epsilon,objective_alpha=.5,learn=a.learn)
  repo=Path(__file__).resolve().parents[2]
  sources={str(x.resolve().relative_to(repo)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [x for x in Path(__file__).parent.glob('bd_*.py') if not x.name.endswith('_tests.py')]+[Path('models/modules/voxel_edit_controller.py'),Path('models/route6/model.py'),Path('models/network.py'),Path('experiments/route12/planning_input.py')]}
  sources['initial_checkpoint']=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()
  if (root/'config.json').exists():
   if not a.resume:p.error('Use a new directory or --resume')
   if json.loads((root/'config.json').read_text())!=config:p.error('Saved configuration mismatch')
   if json.loads((root/'sources.json').read_text())!=sources:p.error('Source mismatch')
  else:
   atomic_json(root/'config.json',config);atomic_json(root/'sources.json',sources)
   import shutil
   for relative in sources:
    if relative=='initial_checkpoint':continue
    target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/relative,target)
  torch.set_num_threads(2)
  torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);rng=torch.Generator().manual_seed(a.seed)
  if a.cpu_diagnostic:
   from .cpu_diagnostic import Corpus,Preview,factory
   from experiments.route10.data import Corpus as Base
   Base.__init__.__kwdefaults__['worker_factory']=factory
  else:
   from .shared_input import Corpus
   Preview=AnchorPreview
  class LiveCorpus(Corpus):
   def observation(self,env,q):
    if a.observer_stage=='fixed':return super().observation(env,q)
    self.load_observer()
    if not hasattr(self,'where'):
     self.where=PruneWhere(self.observer);self.where.attach(self.observer)
    self.where.trace=[]
    original=planning_input.forward
    def traced(*args,**kwargs):
     result=original(*args,**kwargs)
     with torch.enable_grad():self.where_logp=self.where.score(result[1])
     return result
    with patch.object(planning_input,'forward',traced):return super().observation(env,q)
  corpus=LiveCorpus(root,a.budget,a.reuse_run)
  try:
   if a.mode=='train' and a.series not in corpus.groups['train']:p.error('Training is restricted to the declared training split')
   if a.series not in corpus.records:p.error('Unknown registered frame')
   corpus.load_observer()
   observer_checkpoint=root/'protected/observations_42.pth'
   provenance=dict(initial_edit_checkpoint=str(ORIGINAL),initial_edit_sha256=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),observer_checkpoint=str(observer_checkpoint),observer_sha256=hashlib.sha256(observer_checkpoint.read_bytes()).hexdigest())
   if (root/'provenance.json').exists() and json.loads((root/'provenance.json').read_text())!=provenance:raise ValueError('Initial/reference checkpoint changed; refusing resume')
   atomic_json(root/'provenance.json',provenance)
   if a.observer_stage=='where':corpus.where=PruneWhere(corpus.observer);corpus.where.attach(corpus.observer);corpus.where.rng=rng
   preview=Preview(root,corpus) if a.cpu_diagnostic else Preview(root)
   from utils.bdrate.io import read_vertices
   original_gt_points=len(read_vertices(corpus.records[a.series]['entry']['source'])[0])
   model=Models(corpus,torch.load(ORIGINAL,map_location='cpu'));model.second['actor']=ContextActor.inherit(model.second['actor'],True)
   first_planner.group_pool=joint_trace.group_pool;first_planner.top_decision=joint_trace.top_decision;first_planner.select_first=joint_trace.select_first;joint_trace.install(model)
   model.second['actor']._joint_reference=(copy.deepcopy(model.second['actor']).requires_grad_(False),)
   model.requires_grad_(True)
   model.first['root'].decision.requires_grad_(False);model.first['root'].count.dual.requires_grad_(False)
   opts={k:torch.optim.AdamW([x for x in getattr(model,k).parameters() if x.requires_grad],lr=1e-5 if k=='first' else 1e-4,weight_decay=0) for k in ['first','second']}
   if a.observer_stage=='where':opts['observer']=torch.optim.AdamW([x for x in corpus.where.parameters() if x.requires_grad],lr=1e-6,weight_decay=0)
   records=[];baseline=0.;start=0;checkpoint_training_step=0
   if a.resume or a.mode=='evaluate':
    checkpoint_path=a.checkpoint or source_root/'latest.pth'
    if a.mode=='evaluate':atomic_json(root/'evaluation_request.json',dict(checkpoint=str(checkpoint_path),sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),source_run=str(source_root)))
    d=torch.load(checkpoint_path,map_location='cpu');checkpoint_training_step=d['records'][-1]['training_step'] if d['records'] else 0
    model.load_state_dict(d['model']);records=d['records'] if a.mode=='train' else [];baseline=d['baseline'];start=len(records)
    if a.observer_stage=='where':corpus.where.load_state_dict(d['observer'])
    for k,v in opts.items():v.load_state_dict(d['optimizer'][k])
    rng.set_state(d['rng']);torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
   if a.mode=='train' and start>a.curves:p.error('--curves is a cumulative target smaller than completed history')
   cfg=dict(bd_sample_proposals=a.mode=='train' and a.epsilon>0,horizon=10000,exploration=a.epsilon if a.mode=='train' else 0.,exploration_mode='stage',observer_every=0,root_anchor=.1,first_lr=1e-5,second_lr=1e-4,basic_weight=0.,second_baseline='anchor',credit_estimator='sampled',replay=.04,joint_second_kl=.02,clip_mode='module',clip=1.)
   if a.mode=='train' and not a.resume:
    torch.save(dict(model=model.state_dict(),observer=corpus.where.state_dict() if a.observer_stage=='where' else None,optimizer={k:v.state_dict() for k,v in opts.items()},baseline=baseline,records=[],rng=rng.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()),root/'initial.pth')
   for cycle in range(start,a.curves):
    tick=time.perf_counter();used=corpus.budget.used
    # Same-weight greedy curve is action-independent for this sampled trajectory.
    from .bd_objective import measured
    greedy_rows=[];greedy_cfg=dict(cfg,exploration=0.,bd_sample_proposals=False)
    from .validation_guard import preserve_rng
    @preserve_rng
    def greedy_curve():
     if a.observer_stage=='where':corpus.where.stochastic=False
     for q0 in WIDTHS:
      env0=corpus.environment(a.series);env0.inputs_ready.pop(q0,None)
      g=_update(model,{},corpus,preview,a.series,q0,a.seed,greedy_cfg,rng,{},0)
      greedy_rows.append(dict(g['_bd_row'],voxel_size=q0))
    baseline_environment_steps=0
    if cycle==0 and a.mode=='train':
     rng_before_baseline=rng.get_state()
     try:greedy_curve()
     finally:rng.set_state(rng_before_baseline)
     initial_greedy=measured(corpus.native_curve(a.series),greedy_rows)
     atomic_json(root/'initial_greedy_rd.json',dict(summary=initial_greedy,rows=greedy_rows))
     baseline=initial_greedy['j_bd'];baseline_environment_steps=9
    baseline_now=baseline
    if a.observer_stage=='where':corpus.where.stochastic=a.mode=='train' and a.epsilon>0
    batch=CurveBatch(model,baseline_now);details=[];scorer_points=[]
    observer_version=tuple(x._version for x in corpus.where.parameters()) if a.observer_stage=='where' else None
    for q in WIDTHS:
     env=corpus.environment(a.series);env.inputs_ready.pop(q,None)
     result=_update(model,{k:v for k,v in opts.items() if k in ('first','second')} if a.mode=='train' else {},corpus,preview,a.series,q,a.seed,cfg,rng,{},0)
     lp=result.pop('_bd_logp');aux=result.pop('_bd_aux');row=result.pop('_bd_row');scorer_points.append((result.pop('_bd_anchor'),result.pop('_bd_options')))
     if observer_version is not None:
      if observer_version!=tuple(x._version for x in corpus.where.parameters()):raise RuntimeError('Observer changed mid-curve')
      lp=lp+corpus.where_logp;aux=aux+.01*corpus.where.kl
     result['collection_has_backward']=False
     result['policy_kl_aux']=result.pop('loss')
     for old_key in ('pg','policy_first','policy_second','scorer','rank','regret','improved','false_accept','selected_both_improve','new_success','candidate_both_count','advantage_first','advantage_second','reward','gain_basic','gain_additional','gain_total','second_credit','expected_selection_rd','terminal_cost_variance'):
      result['diagnostic_single_j_'+old_key]=result.pop(old_key)
     if observer_version is not None:
      result['observer_initial_pool_kl']=float(corpus.where.kl.detach())
      result['observer_policy_trace']=getattr(corpus.where,'last_trace',None)
      if corpus.where.trace:
       z,order,reference=corpus.where.trace[0];mask=torch.isfinite(z)
       result['observer_tv']=float((z[mask].softmax(0)-reference[mask].softmax(0)).abs().sum().detach()/2)
       top=z[mask].detach().topk(min(2,int(mask.sum())))
       result['observer_margin']=float(top.values[0]-top.values[1]) if len(top.values)==2 else None
       attempted=getattr(corpus.where,'last_attempted',0);sorted_scores=z[mask].detach().sort(descending=True).values
       result['observer_attempted_prefix_length']=attempted
       result['observer_sorted_prefix_margin']=float(sorted_scores[attempted-1]-sorted_scores[attempted]) if 0<attempted<len(sorted_scores) else None
     result['original_gt_points']=original_gt_points;result['bpp_original_gt']=row['bits']/original_gt_points
     batch.add(q,row,lp,aux);details.append(json_safe(dict(q=q,**result)));atomic_json(root/'partial_curve.json',dict(curve=cycle+1,complete=False,points=details));print('CURVE_POINT',cycle+1,q,flush=True)
    base=corpus.native_curve(a.series)
    baseline_contract=[{k:r.get(k) for k in ('voxel_size','bits','d1_psnr','d2_psnr','native_contract','quality_contract')} for r in base]
    baseline_path=root/'baseline_rd.json'
    if baseline_path.exists():
     if json.loads(baseline_path.read_text())['contract']!=baseline_contract:raise ValueError('Baseline RD changed across resume')
    else:atomic_json(baseline_path,dict(series=a.series,contract=baseline_contract,rows=base))
    loss,pg,m=batch.loss(base)
    from .bd_objective import scorer_curve_loss
    value_loss=scorer_curve_loss(model.second['scorer'],base,batch.rows,scorer_points) if a.mode=='train' else next(model.parameters()).sum()*0
    loss=loss+.15*value_loss
    before={k:v.detach().clone() for k,v in model.named_parameters()}
    obefore={k:v.detach().clone() for k,v in corpus.where.named_parameters()} if observer_version else {}
    for opt in opts.values():opt.zero_grad(set_to_none=True)
    gradient_audit={};pg_audit={}
    if a.mode=='train' and a.learn=='joint' and pg.requires_grad:
     for key,opt in opts.items():
      ps=[x for g in opt.param_groups for x in g['params'] if x.requires_grad]
      gs=torch.autograd.grad(pg,ps,retain_graph=True,allow_unused=True)
      pg_audit[key]=dict(nonzero=sum(int(torch.count_nonzero(g)) for g in gs if g is not None),norm=sum(float(g.double().square().sum()) for g in gs if g is not None)**.5)
    if a.mode=='train' and a.learn=='joint':
     loss.backward()
     for key,opt in opts.items():
      ps=[x for g in opt.param_groups for x in g['params']]
      gradient_audit[key]=dict(registered=sum(x.numel() for x in ps),present=sum(x.numel() for x in ps if x.grad is not None),nonzero=sum(int(torch.count_nonzero(x.grad)) for x in ps if x.grad is not None),norm=sum(float(x.grad.double().square().sum()) for x in ps if x.grad is not None)**.5)
     for opt in opts.values():
      torch.nn.utils.clip_grad_norm_([x for g in opt.param_groups for x in g['params']],1.,error_if_nonfinite=True);opt.step()
    updated={k:int(torch.count_nonzero(v.detach()-before[k])) for k,v in model.named_parameters()}
    oupdated={k:int(torch.count_nonzero(v.detach()-obefore[k])) for k,v in corpus.where.named_parameters()} if observer_version else {}
    record=dict(mode=a.mode,learn=a.learn,baseline_bd=baseline_now,baseline_kind='initial_greedy' if baseline_environment_steps else ('previous_ema' if a.mode=='train' else 'evaluation_unused'),baseline_environment_steps=baseline_environment_steps,environment_steps=9*(cycle+1)+sum(r.get('baseline_environment_steps',0) for r in records)+baseline_environment_steps,curve=cycle+1,training_step=9*(cycle+1) if a.mode=='train' else checkpoint_training_step,optimizer_updates=cycle+1 if a.mode=='train' and a.learn=='joint' else 0,**m,pg_loss=float(pg.detach()) if a.mode=='train' else None,optimization_loss=float(loss.detach()) if a.mode=='train' else None,scorer_bd_loss=float(value_loss.detach()) if a.mode=='train' else None,seconds=time.perf_counter()-tick,new_actual=corpus.budget.used-used,updates=updated,observer_updates=oupdated,gradient_audit=gradient_audit,bd_pg_audit=pg_audit)
    records.append(record);atomic_json(root/f'curve_{cycle+1:06d}.json',dict(summary=record,points=details));baseline=.9*baseline+.1*m['j_bd']
    payload=dict(model=model.state_dict(),observer=corpus.where.state_dict() if observer_version else None,optimizer={k:v.state_dict() for k,v in opts.items()},baseline=baseline,records=records,rng=rng.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
    torch.save(payload,root/'latest.tmp');(root/'latest.tmp').replace(root/'latest.pth')
    save_csv(root/'curves.csv',[{k:v for k,v in x.items() if not isinstance(v,(dict,list))} for x in records]);render(root,records);print('MEASURED_BD',m['d1'],m['d2'],flush=True)
  finally:corpus.close()


def render(root,records):
 from .safe_monitor import png
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import pyplot as plt
 for name,keys in [('measured_bd',['d1','d2','j_bd']),('optimization',['pg_loss','optimization_loss']),('time',['seconds','new_actual'])]:
  fig,ax=plt.subplots(figsize=(9,4))
  for key in keys:ax.plot([r['training_step'] for r in records],[r[key] for r in records],'.-',label=key)
  ax.set_xlabel('Training Step (completed quantization conditions)');ax.legend();fig.tight_layout();png(fig,root/(name+'.png'))

if __name__=='__main__':main()
