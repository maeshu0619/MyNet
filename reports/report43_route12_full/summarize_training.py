import ast,inspect,json,csv,collections,hashlib
from pathlib import Path
import numpy as np,torch
from experiments.route12.full_observer import FullObserver
O=Path(__file__).resolve().parent;P=Path('/data/maejima/log/independent_experiments')
A=P/'report43_cpu_full_v4';init=torch.load(A/'initial.pth',map_location='cpu');end=torch.load(A/'latest.pth',map_location='cpu')
owner=FullObserver.__new__(FullObserver)
tree=ast.parse(inspect.getsource(FullObserver));assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='_allowed_heads' for t in n.targets));object.__setattr__(owner,'_allowed_heads',ast.literal_eval(assignment.value))
params={}
for layer in json.load(open(O.parent/'report40_route12_observer/layers.json')):
 for field,shape in layer['shapes'].items():
  name='.'.join(v for v in [layer['name'],field] if v);params[name]=int(np.prod(shape))
assert sum(params.values())==625792

def group(name):
 if name.startswith('encoder.'):return 'observer.encoder'
 if name.startswith('point_transformer_feature_adapter.'):return 'observer.adapter'
 if owner.allowed(name):return 'observer.heads'
 return 'observer.fixed/'+name.split('.')[0]

inventory=collections.defaultdict(lambda:dict(total=0,changed=0,names=[]))
for name,count in params.items():
 r=inventory[group(name)];r['total']+=count;r['names'].append(name)
 r['changed']+=int(torch.count_nonzero(end['observer']['network.'+name]-init['observer']['network.'+name]))
rows=[]
for key,data in inventory.items():
 rows.append(dict(module=key,elements=data['total'],changed_after8=data['changed'],trainable_final=not key.startswith('observer.fixed'),reason='current observation policy/representation' if not key.startswith('observer.fixed') else 'unused mode or inactive control in the executed policy; compatibility retained',parameter_names=';'.join(data['names'])))
with (O/'observer_inventory.csv').open('w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

results={}
for label,name in [('rb','report43_cpu_full_v4'),('curve','report43_cpu_curve_control')]:
 root=P/name;records=json.loads((root/'history.json').read_text());module_stats={}
 for key in records[0]['updates']:
  module_stats[key]=dict(total=records[-1]['primary_pg_audit'][key]['total'],trainable=records[-1]['primary_pg_audit'][key]['trainable'],
    primary_nonzero_max=max(r['primary_pg_audit'][key]['nonzero'] for r in records),gradient_present_max=max(r['gradient_audit'][key]['present'] for r in records),
    total_gradient_nonzero_max=max(r['gradient_audit'][key]['nonzero'] for r in records),updated_max=max(r['updates'][key] for r in records),
    update_curves=sum(r['updates'][key]>0 for r in records),clipped_curves=sum(r['gradient_audit'][key]['norm']>1 for r in records),
    pre_norm=[r['gradient_audit'][key]['norm'] for r in records],post_norm=[r['post_clip_audit'][key]['norm'] for r in records],
    relative_updates=[r['relative_updates'][key] for r in records])
 seconds=[r['update_seconds'] for r in records];cold=[r['update_seconds'] for r in records if r['new_actual']>0]
 results[label]=dict(root=str(root),curves=len(records),training_step=records[-1]['training_step'],optimizer_updates=records[-1]['optimizer_updates'],
  d1=[r['d1'] for r in records],d2=[r['d2'] for r in records],j_bd=[r['j_bd'] for r in records],observer_sampled=[r['observer_sampled_points'] for r in records],
  primary_objective='real nine-point strict Akima BD; nonlinear point replacements' if label=='rb' else 'real nine-point strict Akima BD; common past-EMA advantage',
  new_actual=[r['new_actual'] for r in records],total_new_actual=sum(r['new_actual'] for r in records),
  actual_budget_used=json.loads((root/'actual_budget.json').read_text())['used'],budget_cap=400,
  time=dict(mean=float(np.mean(seconds)),median=float(np.median(seconds)),p95=float(np.percentile(seconds,95)),warm_only=[r['update_seconds'] for r in records if r['new_actual']==0],with_new_actual_mean=float(np.mean(cold))),
  learning_rates=records[-1]['learning_rates'],main_peak_rss_mib=max(r['main_peak_rss_mib'] for r in records),modules=module_stats)
initial_rows=json.loads((A/'initial_training_5c52b6deb363.json').read_text())['points']
alias=[]
for path in sorted(A.glob('curve_*.json')):
 v=json.loads(path.read_text())
 for a,b in zip(initial_rows,v['points']):
  physical=(a['streams_sha256']==b['streams_sha256'] and a['decoded_sha256']==b['decoded_sha256'])
  alias.append(dict(curve=v['summary']['curve'],q=b['q'],prune_changed=a['prune_hash']!=b['prune_hash'],plan_changed=a['final_plan_sha256']!=b['final_plan_sha256'],physical_equal=physical,n0_delta=b['n0']-a['n0'],n1_delta=b['n1']-a['n1'],bits_delta=b['bits']-a['bits']))
(O/'training_point_changes.json').write_text(json.dumps(alias,indent=2))
parameter_summary=dict(total_preprocessing=644062,maximum_trainable=508102,ratio_percent=100*508102/644062,editing_total=18270,editing_trainable=17598,observer_total=625792,observer_trainable=490504,observer_fixed=135288,root_unused_fixed=672,observer_buffers=1533,editing_buffers=232,external_codec_included=False)
results['parameter_summary']=parameter_summary
(O/'training_summary.json').write_text(json.dumps(results,indent=2));print(parameter_summary);print({k:v['time'] for k,v in results.items() if k!='parameter_summary'})
