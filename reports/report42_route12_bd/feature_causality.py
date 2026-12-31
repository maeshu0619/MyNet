"""Read-only observer suffix ablation with actual hybrid-run inputs; zero new Actual."""
import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch
from models.route6.model import configuration,load_model,forward
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.bd_features import PruneFeatures
from experiments.route12.plan import compile_atomic
from experiments.route12.bd_objective import WIDTHS
from experiments.native_rd_search.pilot import PREV
from utils.bdrate.io import read_vertices,sha256
O=Path(__file__).parent;run=Path('/data/maejima/log/independent_experiments/report42_continuous2_fusion_v2')
record=json.loads((run/'split.json').read_text())['train']['loot'];source=record['entry']['source_sha256'];cloud=Path(record['entry']['source']).stem
legacy=Path(record['reuse'])/'frames'/cloud
if not (legacy/'GT.ply').exists():legacy=PREV/'frames'/cloud
with torch.random.fork_rng(devices=[]):
 torch.manual_seed(42);m=load_model(run/'protected/observations_42.pth',configuration(O/'feature_causality_cache','cpu'),legacy=True).requires_grad_(False)
m.args.route6_allow_adjust=True;m.args._global_train_step=0
a=PruneWhere(m);a.feature_path=PruneFeatures(m);a.feature_path.attach();a.attach(m)
a.load_state_dict(torch.load(run/'latest.pth',map_location='cpu')['observer']);a.stochastic=False
rows=[];torch.set_num_threads(8)
for q in WIDTHS:
 path=run/'live_inputs'/source/str(q)/'grid.ply';x=read_vertices(path)[0];old=legacy/('v_'+str(q))/'grid.ply'
 if old.is_file() and sha256(old)!=sha256(path):
  assert np.array_equal(x,read_vertices(old)[0]);path=old
 contexts=[f for f in (run/'observation_context'/source/str(q)).glob('*.npz') if len(f.stem)==64];assert len(contexts)==1
 import shutil
 original_context=contexts[0];local_context=O/'feature_causality_inputs'/str(q)/original_context.name;local_context.parent.mkdir(parents=True,exist_ok=True)
 for f in original_context.parent.glob(original_context.name+'*'):
  shutil.copyfile(f,local_context.parent/f.name)
 contexts=[local_context]
 reference=None;cases=[]
 for stage in (2,3,4):
  a.feature_path.set_stage(stage);a.trace=[];np.random.seed(42);tick=time.perf_counter()
  with torch.random.fork_rng(devices=[]),torch.no_grad():
   torch.manual_seed(42);y,debug,_=forward(m,x,path,contexts[0],q,False)
  plan=compile_atomic(x,debug['single_plan_shadow_teacher']['candidates'],('Prune',))
  z=a.trace[0][0].detach();ids=debug['_joint_candidate_ids'];result=dict(stage=stage,seconds=time.perf_counter()-tick,prune_count=len(plan.remove),prune_hash=hashlib.sha256(plan.remove.tobytes()).hexdigest(),
    full_atom_hash=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),pool_sha=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest())
  if reference is None:reference=(result,z.clone())
  finite=torch.isfinite(z)&torch.isfinite(reference[1]);result['max_logit_change_from_where']=float((z[finite]-reference[1][finite]).abs().max())
  result['prune_equal_to_where']=result['prune_hash']==reference[0]['prune_hash'];result['pool_equal_to_where']=result['pool_sha']==reference[0]['pool_sha']
  cases.append(result)
 rows.append(dict(q=q,input=str(path),input_sha256=sha256(path),native_context=str(contexts[0]),native_context_sha256=sha256(contexts[0]),cases=cases));print(q,[(v['stage'],v['prune_equal_to_where'],v['max_logit_change_from_where']) for v in cases],flush=True)
(O/'feature_causality.json').write_text(json.dumps(dict(checkpoint=str(run/'latest.pth'),checkpoint_sha256=sha256(run/'latest.pth'),native_contract=json.loads((run/'provenance.json').read_text())['native_contract'],points=rows,new_actual=0,
 scope='Same trained Where parameters; inference stage switch disables learned Adapter/fusion paths without changing or overwriting any saved weights. CPU observer Forward uses the exact saved hybrid Native contexts. It is not a new Codec/BD evaluation.'),indent=2))
