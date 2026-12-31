"""Summarize existing logs/checkpoints only; no Codec calls."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
processes={r['label']:r for r in json.loads((O/'comparison_processes_v2.json').read_text())}
result={}
for label in 'ABC':
 root=B/f'report42_compare_{label}_8_v2';rows=json.loads((root/'history.json').read_text());first=torch.load(root/'initial.pth',map_location='cpu');last=torch.load(root/'latest.pth',map_location='cpu')
 groups={}
 for area in ('model','observer'):
  if first[area] is None:continue
  for key,x in first[area].items():
   y=last[area][key];name=key.split('.')
   group='.'.join(name[:2]) if area=='model' else 'observer.'+('where' if name[0] in ('actor','proposal') else name[1])
   groups.setdefault(group,dict(elements=0,changed=0));groups[group]['elements']+=x.numel();groups[group]['changed']+=int(torch.count_nonzero(y-x))
 gpu=[int(v['gpu'].split(',')[0]) for v in processes[label]['gpu_samples'] if len(v['gpu'].split(','))==2]
 utilization=[int(v['gpu'].split(',')[1]) for v in processes[label]['gpu_samples'] if len(v['gpu'].split(','))==2]
 seconds=[r['seconds'] for r in rows];result[label]=dict(collection_seconds=dict(mean=float(np.mean(seconds)),median=float(np.median(seconds)),p95=float(np.percentile(seconds,95)),maximum=max(seconds)),
 optimizer_transaction_seconds=dict(mean=float(np.mean([r['update_seconds'] for r in rows]))),
 gpu_device_sample_peak_mib=max(gpu),gpu_utilization_sample_mean=float(np.mean(utilization)),main_peak_rss_mib=max(r['main_peak_rss_mib'] for r in rows),
 checkpoint_difference=groups,new_actual=sum(r['new_actual'] for r in rows),measured_points=9*len(rows))
 timings={}
 for f in root.glob('curve_*.json'):
  for point in json.loads(f.read_text())['points']:
   for k,v in point.items():
    if k.endswith('_seconds') and isinstance(v,(int,float)):timings.setdefault(k,[]).append(v)
 result[label]['point_timing_mean_seconds']={k:float(np.mean(v)) for k,v in timings.items()}
(O/'performance_and_weights.json').write_text(json.dumps(result,indent=2))
# Preserve exact final hybrid verification, zero fresh physical Actual in its legal warm cache.
p=B/'report42_hybrid18_final/summary.json'
x=json.loads(p.read_text());(O/'hybrid18_final_summary.json').write_text(json.dumps(dict(result=x,new_actual=0,cache_condition='legal warm physical cache; live Network/Native forwards still executed'),indent=2))
print({k:{n:v[n] for n in ('collection_seconds','gpu_device_sample_peak_mib','main_peak_rss_mib','new_actual')} for k,v in result.items()})
