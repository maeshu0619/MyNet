"""Only the missing three-frame A/B post evaluations; reuse initial+C results."""
import sys,json,time,subprocess
from pathlib import Path
O=Path(__file__).resolve().parent;B=Path('/data/maejima/log/independent_experiments')
while True:
 p=O/'latest_qualification_processes.json'
 if p.exists():
  rows=json.loads(p.read_text())
  if any(r['returncode'] for r in rows):raise RuntimeError('Qualification failed; diagnose before extra evaluations')
  if len(rows)==2:break
 time.sleep(5)
names=['development/8i_longdress_longdress_vox10_1301_59162967','development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0','development/8i_soldier_soldier_vox10_0687_7a2d41df']
results={}
for label in 'AB':
 run=B/f'report42_compare_{label}_8_v2';code=O/f'eval_bundle_{label}_v4/myNet';out=B/f'report42_full_dev_{label}_other3'
 args=[sys.executable,'-B','snapshot_entry.py','--test_route','12','--bd-curve-policy','--mode','evaluate','--run-root',str(run),'--checkpoint',str(run/'latest.pth'),'--output',str(out),'--series',','.join(names),'--reuse-run',str(B/'report42_full_dev_initial_other3'),'--reuse-run',str(run),'--budget','100']
 with (O/f'full_dev_{label}.log').open('w') as log:subprocess.run(args,cwd=code,stdout=log,stderr=subprocess.STDOUT,check=True)
 data=json.loads((out/'evaluation.json').read_text())['series'];data += [r for r in json.loads((B/f'report42_post_{label}_v4/evaluation.json').read_text())['series'] if r['series'].startswith('development/')]
 results[label]=dict(args=args,valid=all(r['valid'] for r in data),d1=sum(r['d1'] for r in data)/4,d2=sum(r['d2'] for r in data)/4,j_bd=sum(r['j_bd'] for r in data)/4,series=data)
 (O/'full_development_AB.json').write_text(json.dumps(results,indent=2))
print({k:{n:v[n] for n in ('d1','d2','j_bd')} for k,v in results.items()},flush=True)
