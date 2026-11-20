"""Read-only aggregation of completed independent RD/joint-policy experiments."""
import argparse,hashlib,itertools,json,math,statistics
from pathlib import Path
import numpy as np
import torch


def read_rows(path):return [json.loads(v) for v in path.read_text().splitlines()] if path.is_file() else []
def mean(values):return float(np.mean(values)) if values else None


def run(folder):
 rows=read_rows(folder/'checkpoints/compression_conditions.jsonl');grads=read_rows(folder/'gradients.jsonl')
 result=dict(measured_steps=len(rows),completed=(folder/'completed.json').is_file())
 if rows:
  result.update(actual_C_mean=mean([r['actual_percent'] for r in rows]),geometry_mean=mean([r['precodec_geometry'] for r in rows]),
   operation_ratios={op:mean([r['ratios'][op] for r in rows]) for op in ('Add','Prune','Adjust')},
   noop_steps=sum(not any(r['counts'].values()) for r in rows),
   conditions=[dict(condition=r['condition'],actual_C=r['actual_percent'],geometry=r['precodec_geometry'],counts=r['counts'],rd=r.get('rd_objective')) for r in rows])
  rd=[r['rd_objective'] for r in rows if r.get('rd_objective')]
  if rd:result.update(quality_nondegraded=sum(v['quality_ok'] for v in rd),rd_cost_mean=mean([v['cost'] for v in rd]))
 if grads:
  result['gradients']={}
  for role in grads[0]['modules']:
   result['gradients'][role]={}
   for source in ('actual_compression_policy','geometry','decoded_quality','q_control_variate','entropy'):
    values=[g['actual_sources'].get(source,{}).get(role,{}) for g in grads]
    result['gradients'][role][source]=dict(l2=mean([10*v.get('l2',0.) for v in values]),rms=mean([10*v.get('rms',0.) for v in values]))
   result['gradients'][role].update(after_replacement_l2=mean([g['stages'].get('after_replacement',{}).get(role,{}).get('l2',0.) for g in grads]),
      before_clip_l2=mean([g['stages'].get('before_clip',{}).get(role,{}).get('l2',0.) for g in grads]),
      after_clip_l2=mean([g['modules'][role]['clipped']['l2'] for g in grads]),after_clip_rms=mean([g['modules'][role]['clipped']['rms'] for g in grads]),
      update_l2=mean([g['modules'][role]['update_l2'] for g in grads]),
      relative_update=mean([g['modules'][role]['relative_update'] for g in grads if g['modules'][role]['relative_update'] is not None]),
      updates=sum(g['modules'][role]['update_l2']>0 for g in grads),
      clip_fraction=mean([g['stages'].get('before_clip',{}).get(role,{}).get('l2',0.)>g['modules'][role]['clipped']['l2']+1e-6 for g in grads]))
 for name in ('fixed_validation','validation_measurements','value_metrics','completed'):
  f=folder/(name+'.json')
  if f.is_file():result['completion' if name=='completed' else name]=json.loads(f.read_text())
 return result


def conflicts(root):
 output={}
 for role in ('actor_shared','prune_where','add_where','adjust_where','coarse_amount','feature_adapter'):
  pairs=[];means=[]
  for seed in (0,1):
   paths=sorted((root/('conflict_two_frames_seed%d'%seed)).glob('source_vectors_*.pth'))
   if len(paths)!=12:continue
   data=[torch.load(p,map_location='cpu')['actual_compression_policy'][role] for p in paths]
   for block in (data[:6],data[6:]):
    for a,b in itertools.combinations(block,2):
     d=a.norm()*b.norm()
     if d>0:pairs.append(float(torch.dot(a,b)/d))
   averaged=[(a+b)*.5 for a,b in zip(data[:6],data[6:])]
   for a,b in itertools.combinations(averaged,2):
    d=a.norm()*b.norm()
    if d>0:means.append(float(torch.dot(a,b)/d))
  output[role]=dict(valid_frame_seed_pairs=len(pairs),negative=sum(v<0 for v in pairs),minimum=min(pairs) if pairs else None,
       averaged_pairs=len(means),negative_after_frame_average=sum(v<0 for v in means))
 return output


def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);o=p.parse_args();o.out.mkdir(exist_ok=False)
 names=('control6','rd_smoke6_v3','joint_legacy6','final_joint_rd6','final_joint_rd_cv6','joint_final_gradient6')
 result=dict(before_commit=(o.root/'head.txt').read_text().strip(),runs={n:run(o.root/n) for n in names},condition_conflicts=conflicts(o.root))
 for name,path in [('objective_comparison','objective_comparison/summary.json'),('Q_unseen_actions','q_unseen_action_audit/summary.json'),('schedule_control_audit','schedule_audit/summary.json'),('false_controlled','false_controlled_comparison.json'),('bd_rate','bd_final_joint/summary.json'),('bd_status','bd_final_joint/run_status.json'),('bd_control','bd_control6/summary.json'),('bd_control_status','bd_control6/run_status.json')]:
  f=o.root/path
  if f.is_file():result[name]=json.loads(f.read_text())
 manifest=json.loads((o.root/'final_source_manifest.json').read_text());result['changed_frozen_sources']=[p for p,h in manifest.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
 audit=json.loads((o.root/'final_joint_rd6/warm_start_audit.json').read_text());result['original_checkpoint_unchanged']=hashlib.sha256(Path(audit['path']).read_bytes()).hexdigest()==audit['sha256']
 (o.out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
 import csv
 rows=[]
 for name,r in result['runs'].items():
  for role,g in r.get('gradients',{}).items():
   row=dict(run=name,module=role)
   for source in ('actual_compression_policy','geometry','decoded_quality','q_control_variate','entropy'):
    row[source+'_l2']=g[source]['l2'];row[source+'_rms']=g[source]['rms']
   row.update({k:v for k,v in g.items() if k not in ('actual_compression_policy','geometry','decoded_quality','q_control_variate','entropy')});rows.append(row)
 if rows:
  with (o.out/'gradient_comparison.csv').open('x',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(o.out/'summary.json')

if __name__=='__main__':main()
