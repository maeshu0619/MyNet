import json,torch,csv,hashlib
from pathlib import Path
O=Path(__file__).parent;R=Path('/data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b');P=R/'protected'
small=[]
for f in ['root','prune','fine','top','actor64','selector64']:
 d=torch.load(P/(f+'.pth'),map_location='cpu')
 item={'file':f,'keys':list(d),'history_length':len(d.get('history',[])),'bank_evidence':[]}
 for k in ('bank_sha256','bank_hashes'):
  for path,h in d.get(k,{}).items():
   p=Path(path);entry={'path':path,'sha256_recorded':h,'exists':p.exists()}
   if p.is_file():
    v=json.loads(p.read_text());entry.update({key:v.get(key) for key in ('frame','voxel','q','source') if key in v})
   item['bank_evidence'].append(entry)
 if f=='actor64':
  for key in ('history','baseline','value_groups','phase','seen','replay','scheduler'):
   v=d.get(key);item[key+'_len']=len(v) if hasattr(v,'__len__') else v
  item['optimizer_lrs']={k:[g['lr'] for g in d[k]['param_groups']] for k in ('opt_actor','opt_value')}
 small.append(item)
(O/'lineage_bank_details.json').write_text(json.dumps(small,indent=2,default=str,ensure_ascii=False))
protocol=json.load(open('/data/maejima/log/independent_experiments/route9_20261209_130303/protocol.json'))
records={g:[{'index':i,'id':r['entry']['id'],'source':r['entry']['source'],'hash':r['entry']['source_sha256']} for i,r in enumerate(protocol.get(g,[]))] for g in ('train','validation')}
(O/'ancestral_protocol_frames.json').write_text(json.dumps(records,indent=2))
summary=json.load(open(O/'latest_log_excerpt.json'));rows=summary['last64'];cols=summary['columns']
csv.field_size_limit(100000000)
with (R/'training.csv').open() as f:
 rows=list(csv.DictReader(f))
import numpy as np
metrics={}
for key in ('seconds','step_seconds','time','new_actual','reused','keep','regret','cf_candidates','cf_risk','measured_rd'):
 vals=[]
 for row in rows[-64:]:
  try:vals.append(float(row[key]))
  except (KeyError,ValueError,TypeError):pass
 if vals:metrics[key]={'count':len(vals),'mean':float(np.mean(vals)),'median':float(np.median(vals)),'p95':float(np.percentile(vals,95)),'sum':float(sum(vals))}
(O/'latest_log_statistics.json').write_text(json.dumps({'rows_snapshot':len(rows),'scope':'last64 saved CSV rows, mixed states, not matched Route10 benchmark','metrics':metrics,'time_columns':[k for k in cols if 'seconds' in k]},indent=2))
print(json.dumps({'banks':[(v['file'],len(v['bank_evidence'])) for v in small],'metrics':metrics},ensure_ascii=False))
