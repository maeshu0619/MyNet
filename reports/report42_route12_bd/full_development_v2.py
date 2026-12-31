"""Reuse completed loot validation; evaluate only the remaining three development frames."""
import json,time,sys,subprocess
from pathlib import Path
O=Path(__file__).resolve().parent;B=Path('/data/maejima/log/independent_experiments');run=B/'report42_compare_C_8_v2'
while True:
 p=O/'post_eval_commands_v4.json'
 if p.exists() and any(v['label']=='post_C_v4' for v in json.loads(p.read_text())):break
 time.sleep(5)
code=O/'eval_bundle_C_v4/myNet'
names=['development/8i_longdress_longdress_vox10_1301_59162967','development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0','development/8i_soldier_soldier_vox10_0687_7a2d41df']
results={}
for label,checkpoint in [('initial',run/'initial.pth'),('latest',run/'latest.pth')]:
 out=B/f'report42_full_dev_{label}_other3'
 args=[sys.executable,'-B','snapshot_entry.py','--test_route','12','--bd-curve-policy','--mode','evaluate','--run-root',str(run),'--checkpoint',str(checkpoint),'--output',str(out),'--series',','.join(names),'--reuse-run',str(run),'--budget','200']
 with (O/f'full_dev_{label}.log').open('w') as log:subprocess.run(args,cwd=code,stdout=log,stderr=subprocess.STDOUT,check=True)
 result=json.loads((out/'evaluation.json').read_text());rows=result['series']
 if label=='initial':
  # The initial independent development loot evaluation already exists in the source run.
  import torch
  rows+=torch.load(run/'initial.pth',map_location='cpu')['initial_validation']['series']
 else:
  rows += [r for r in json.loads((B/'report42_post_C_v4/evaluation.json').read_text())['series'] if r['series'].startswith('development/')]
 valid=all(r['valid'] for r in rows)
 results[label]=dict(valid=valid,d1=sum(r['d1'] for r in rows)/4 if valid else None,d2=sum(r['d2'] for r in rows)/4 if valid else None,j_bd=sum(r['j_bd'] for r in rows)/4 if valid else None,series=rows)
 (O/'full_development.json').write_text(json.dumps(results,indent=2))
print(results,flush=True)
