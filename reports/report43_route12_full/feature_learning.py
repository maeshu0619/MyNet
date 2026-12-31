"""Two greedy CPU observation Forwards; no training/Codec/GPU."""
import sys,json,types,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch,numpy as np
from models.route6.model import configuration,load_model,forward
from experiments.route12.full_observer import FullObserver
from experiments.route12.plan import compile_atomic
from utils.bdrate.io import read_vertices

OUT=Path(__file__).parent
root=Path('/data/maejima/log/independent_experiments/report43_cpu_full_v4')
info=json.loads((OUT.parent/'report40_route12_observer/input_manifest.json').read_text())
torch.set_num_threads(2)
network=load_model(info['checkpoint'],configuration(OUT/'feature_learning_cache','cpu'),legacy=True)
network.args.route6_allow_adjust=True
observer=FullObserver(network);observer.set_stage(3);network._full_need_grad=False
x=read_vertices(info['grid'])[0];result={};features={}
adapt=network._adapt_point_transformer_features
def capture(self,value):
    features['coarse']=value.detach().clone()
    output=adapt(value);features['adapted']=output.detach().clone()
    return output
network.__dict__['_adapt_point_transformer_features']=types.MethodType(capture,network)
for label,file in [('initial','initial.pth'),('trained8','latest.pth')]:
    checkpoint=torch.load(root/file,map_location='cpu');observer.load_state_dict(checkpoint['observer'])
    np.random.seed(42);torch.manual_seed(42)
    with observer.active(),torch.no_grad():
        points,debug,_=forward(network,x,info['grid'],info['context'],1.75,False)
        observer.score(debug)
    candidates=[dict(operation=v['operation'],remove_coords=v['remove_coords'],add_coords=v['add_coords']) for v in debug['single_plan_shadow_teacher']['candidates']]
    plan=compile_atomic(x,candidates,('Prune',))
    result[label]=dict(features={k:v.clone() for k,v in features.items()},
        logits={k:v.detach().clone() for k,v in debug['_joint_replay_logits'].items()},
        attempts=debug['_joint_action']['where_prefix_ids'],amount=observer.last_amount_audit,
        prune_sha256=hashlib.sha256(plan.remove.tobytes()).hexdigest(),prune_count=len(plan.remove))
a,b=result['initial'],result['trained8']
comparison=dict(scope='Greedy CPU observation Forward, loot q1.75 training geometry and fixed Native descriptor; not final nine-point performance',
    feature_changes={k:dict(max_abs=float((a['features'][k]-b['features'][k]).abs().max()),
        relative_l2=float((a['features'][k]-b['features'][k]).norm()/a['features'][k].norm().clamp_min(1e-20))) for k in a['features']},
    operations={op:dict(logit_max_abs=float((a['logits'][op]-b['logits'][op]).abs().max()),
        attempted_prefix_changed=a['attempts'][op]!=b['attempts'][op],
        amount_index_initial=a['amount'][op]['index'],amount_index_trained=b['amount'][op]['index'],
        mean_delta=b['amount'][op]['mean']-a['amount'][op]['mean']) for op in a['logits']},
    prune_changed=a['prune_sha256']!=b['prune_sha256'],prune_counts=[a['prune_count'],b['prune_count']])
(OUT/'feature_learning.json').write_text(json.dumps(comparison,indent=2));print(comparison)
