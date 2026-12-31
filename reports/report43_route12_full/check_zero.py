import json,hashlib,sys
from pathlib import Path
import numpy as np
P=Path('/data/maejima/log/independent_experiments');out=Path(__file__).parent
new=P/(sys.argv[1] if len(sys.argv)>1 else 'report43_cached_hybrid_zero_complete');old=P/'report42_hybrid18_current'
results=[]
for f in new.glob('initial_training_*.json'):
 v=json.loads(f.read_text());name=v['summary']['series']
 for p in v['points']:
  previous=json.loads((old/f'{name}_{p["q"]}.json').read_text());ref=previous['reference'];ph=previous['reference_physical']
  plan=ref['final_plan'];planhash=hashlib.sha256(np.asarray(plan['remove'],np.int64).reshape(-1,3).tobytes()+np.asarray(plan['add'],np.int64).reshape(-1,3).tobytes()).hexdigest()
  checks=dict(plan=p['final_plan_sha256']==planhash,bits=p['bits']==ph['bits'],d1=p['d1_psnr']==ph['d1'],d2=p['d2_psnr']==ph['d2'],streams=p['streams_sha256']==ph['streams'],decoded=p['decoded_sha256']==ph['decoded'],chosen=p['chosen']==ref['chosen'],candidate_order=[c['id'] for c in p['candidate_details']]==[c['id'] for c in ref['options']],candidate_plans=[c['plan'] for c in p['candidate_details']]==[c['plan'] for c in ref['options']])
  results.append(dict(name=name,q=p['q'],checks=checks,all_equal=all(checks.values())))
value=dict(points=len(results),all_equal=len(results)==18 and all(r['all_equal'] for r in results),backend='historically measured hybrid replay; CPU current Forward; no GPU/new Actual',new_actual=json.loads((new/'actual_budget.json').read_text())['used'] if (new/'actual_budget.json').exists() else 0,rows=results,revision=json.loads((new/'sources.json').read_text())['experiments/route12/full_run.py'])
(out/(sys.argv[2] if len(sys.argv)>2 else 'initial18_replay.json')).write_text(json.dumps(value,indent=2));print(value['points'],value['all_equal']);print([r for r in results if not r['all_equal']])
