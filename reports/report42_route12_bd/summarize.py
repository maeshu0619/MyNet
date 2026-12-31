import json,csv,statistics
from pathlib import Path
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments');out=[]
for label in 'ABC':
 root=B/f'report42_compare_{label}_8_v2'
 curves=[]
 for p in sorted(root.glob('curve_*.json')):
  if p.stem[6:].isdigit():curves.append(json.loads(p.read_text())['summary'])
 valid=json.loads((root/'validation_history.json').read_text()) if (root/'validation_history.json').exists() else []
 row=dict(label=label,completed=len(curves),validation=[{k:v.get(k) for k in ('curve','d1','d2','j_bd','valid','gate')} for v in valid])
 if curves:
  row.update(training_bd=[dict(curve=r['curve'],d1=r['d1'],d2=r['d2'],j_bd=r['j_bd'],epsilon=r['epsilon'],updated=r['updated']) for r in curves],
   mean_collection_seconds=statistics.mean(r['seconds'] for r in curves),median_collection_seconds=statistics.median(r['seconds'] for r in curves),
   max_collection_seconds=max(r['seconds'] for r in curves),mean_update_seconds=statistics.mean(r['update_seconds'] for r in curves),
   training_new_actual=sum(r['new_actual'] for r in curves),max_main_rss_mib=max(r['main_peak_rss_mib'] for r in curves),
   updated_by_module={k:sum(r['updates'].get(k,0) for r in curves) for k in curves[0]['updates']})
 out.append(row)
(O/'comparison_summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
