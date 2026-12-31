"""Read-only BD teachers from already measured training candidates; no new Actual."""
import sys,json,hashlib,struct,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from types import SimpleNamespace
from experiments.route9_count_joint.collect import SIDE
from experiments.route9.array_ops import unique_rows
from experiments.route10.data import SOURCE
from experiments.route9_rd_explore.run import CACHE
from experiments.route9_allseries.baseline import CASCADE,DOMAIN
from experiments.route9_allseries.measure import OLD,PREV
from experiments.route9_online.foundation import PRIOR
from experiments.route9_toprefine.plan import PREVIOUS
from experiments.route12.bd_objective import measured,WIDTHS
from experiments.route11.inherited_training import outcome
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
cloud='af0df96b52e6d082280c981a06ac69de70265f34cd71590cb1d40796bb2a89bd';contract='b1416219b79295d48b932a7d7ba16d1a83c4f7fb96e8a93bbb8dec1355e0a9c1'
curves=[]
for label in 'ABC':
 for path in sorted((B/f'report42_compare_{label}_8_v2').glob('curve_*.json')):
  if path.stem[6:].isdigit():curves.append((label,json.loads(path.read_text())))
wanted={(p['q'],c['id']) for _,curve in curves for p in curve['points'] for c in p['candidate_details']}
anchor_keys={(p['q'],p['first_bits'],p['first_n0'],p['first_n1']) for _,curve in curves for p in curve['points']}
roots=[B/f'report42_compare_{label}_8_v2' for label in 'ABC']+[B/'report42_compare_A_8_v1',*CACHE,SOURCE,PREV,OLD,CASCADE,DOMAIN,PRIOR,PREVIOUS]
roots=list(dict.fromkeys(Path(p) for p in roots));index={};anchors={};seen=set();scanned=0
for root in roots:
 folder=root/'actual_cache'/contract/cloud
 if not folder.is_dir():continue
 for q in WIDTHS:
  for path in (folder/str(q)).glob('*/*/row.json'):
   if path in seen:continue
   seen.add(path)
   try:
    row=json.loads(path.read_text())
    if any(k not in row for k in ('bits','d1_psnr','d2_psnr')):continue
    raw=Path(row['actual']['streams'][1]).read_bytes();head=SIDE.unpack_from(raw);n=struct.unpack_from('<QQ',raw,SIDE.size)
    row=dict(row,n0=n[0],n1=n[1]);origin=np.asarray(head[4:7],np.int64)
    key=(q,row['bits'],*n)
    if key in anchor_keys:anchors.setdefault(key,[]).append((row,str(path)))
    if q<1.75:continue
    points=np.load(row['actual']['low']).astype(np.int64)[:,1:]+origin//4
    identity=hashlib.sha256(unique_rows(points).tobytes()+np.asarray(n,np.int64).tobytes()+origin.tobytes()).hexdigest();scanned+=1
    if (q,identity) in wanted:index.setdefault((q,identity),[]).append((row,str(path)))
   except (KeyError,FileNotFoundError,ValueError):continue
base=[json.loads((SOURCE/'baselines/loot'/str(q)/'baseline.json').read_text())['native'] for q in WIDTHS]
# Original unedited Native rows can be the exact Keep anchor (e.g. q2).
for q,row in zip(WIDTHS,base):
 raw=Path(row['actual']['streams'][1]).read_bytes();n=struct.unpack_from('<QQ',raw,SIDE.size)
 anchors.setdefault((q,row['bits'],*n),[]).append((row,'original baseline curve'))
results=[]
for label,data in curves:
 selected=[p['row'] for p in data['points']];metric=measured(base,selected)
 assert abs(metric['d1']-data['summary']['d1'])<1e-9 and abs(metric['d2']-data['summary']['d2'])<1e-9
 for i,p in enumerate(data['points']):
  if not p['candidate_details']:continue
  options=[];missing=[]
  # Recover Keep from exact measured bits/counts and both diagnostic axis costs.
  matches=[]
  for row,path in anchors.get((p['q'],p['first_bits'],p['first_n0'],p['first_n1']),[]):
   value=outcome(SimpleNamespace(q=p['q'],gt=base),row)
   if abs(value['d1_cost']-p['first_d1_cost'])<1e-11 and abs(value['d2_cost']-p['first_d2_cost'])<1e-11:matches.append((row,path))
  if p['chosen']=='Keep':matches=[(p['row'],'selected exact Keep')]
  equivalent={(v['bits'],v['d1_psnr'],v['d2_psnr']) for v,path in matches}
  if len(equivalent)!=1:
   results.append(dict(label=label,curve=data['summary']['curve'],q=p['q'],status='unresolved Keep source',matches=len(matches)));continue
  keep,path=matches[0];trial=list(selected);trial[i]=dict(keep,voxel_size=p['q'])
  try:keep_metric=measured(base,trial)
  except ValueError:continue
  options.append(dict(id='Keep',j_bd=keep_metric['j_bd'],d1=keep_metric['d1'],d2=keep_metric['d2'],predicted=[0.,0.]))
  for candidate in p['candidate_details']:
   entries=index.get((p['q'],candidate['id']),[])
   exact=[]
   for candidate_row,candidate_path in entries:
    actual=outcome(SimpleNamespace(q=p['q'],gt=base),candidate_row)
    if candidate['actual'] is not None and all(abs(actual[k]-candidate['actual'][k])<1e-11 for k in ('com','d1_cost','d2_cost')):exact.append((candidate_row,candidate_path))
   if not exact:missing.append(candidate['id']);continue
   row,path=exact[0];trial=list(selected);trial[i]=dict(row,voxel_size=p['q'])
   try:value=measured(base,trial)
   except ValueError:
    missing.append(candidate['id']);continue
   options.append(dict(id=candidate['id'],j_bd=value['j_bd'],d1=value['d1'],d2=value['d2'],predicted=candidate['predicted_gain'],source=path))
  exploit=0 if p['selection']['exploit_index']==0 else p['candidate_details'][p['selection']['exploit_index']-1]['id']
  exploit='Keep' if exploit==0 else exploit
  chosen=next((v for v in options if v['id']==exploit),None)
  if missing or chosen is None:
   results.append(dict(label=label,curve=data['summary']['curve'],q=p['q'],status='incomplete candidate cache',missing=missing));continue
  best=min(options,key=lambda v:v['j_bd']);gains=[[keep_metric['d1']-v['d1'],keep_metric['d2']-v['d2']] for v in options]
  results.append(dict(label=label,curve=data['summary']['curve'],q=p['q'],status='complete',scorer_choice=exploit,best=best['id'],
   regret_bd=chosen['j_bd']-best['j_bd'],false_accept=exploit!='Keep' and max(chosen[k]-keep_metric[k] for k in ('d1','d2'))>1e-9,
   false_reject=exploit=='Keep' and any(min(g)>1e-9 for g in gains[1:]),options=options,gains=gains))
summary={}
for label in 'ABC':
 group=[v for v in results if v['label']==label and v['status']=='complete']
 if group:summary[label]=dict(complete=len(group),mean_regret_bd=float(np.mean([v['regret_bd'] for v in group])),max_regret_bd=max(v['regret_bd'] for v in group),false_accept=sum(v['false_accept'] for v in group),false_reject=sum(v['false_reject'] for v in group),miss_best=sum(v['regret_bd']>1e-9 for v in group))
(O/'counterfactual_audit_complete.json').write_text(json.dumps(dict(scanned=scanned,wanted=len(wanted),found=len(index),summary=summary,points=results,scope='one-point conditional BD on sampled training trajectories; not a deployment result or global oracle; zero new Actual'),indent=2))
print(summary,flush=True)
