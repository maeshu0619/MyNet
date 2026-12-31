"""Independent deterministic post-training and unregistered-name PLY smoke tests."""
import json,time,sys,subprocess,shutil
from export_saved import export
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
O=Path(__file__).resolve().parent;B=Path('/data/maejima/log/independent_experiments');py=sys.executable
while True:
 p=O/'comparison_processes_v2.json'
 if p.exists():
  runs=json.loads(p.read_text())
  if any(r['returncode'] for r in runs):raise RuntimeError('Comparison failed')
  if len(runs)==3:break
 time.sleep(5)
val='development/8i_loot_loot_vox10_1152_9f7fd7c6';results=[]
def execute(args,label,cwd=None):
 tick=time.time()
 with (O/(label+'.log')).open('w') as log:subprocess.run([py,'-B','snapshot_entry.py' if cwd else 'train.py','--test_route','12','--bd-curve-policy']+args,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=cwd)
 results.append(dict(label=label,args=args,seconds=time.time()-tick));(O/'post_eval_commands_v4.json').write_text(json.dumps(results,indent=2))
for label in 'ABC':
 root=B/f'report42_compare_{label}_8_v2';out=B/f'report42_post_{label}_v4'
 # Export each run's exact source revision; the original manifest guard remains active.
 code=export(root,O/f'eval_bundle_{label}_v4')
 template=(O/'runtime_entry_template.txt').read_text().replace('__SOURCE_RUN__',str(root))
 (code/'snapshot_entry.py').write_text(template)
 import hashlib
 (O/f'eval_adapter_{label}_v4.json').write_text(json.dumps(dict(source_run=str(root),codec_root='/home/maejima/MasterEx/myNet',sha256=hashlib.sha256(template.encode()).hexdigest()),indent=2))
 execute(['--mode','evaluate','--run-root',str(root),'--checkpoint',str(root/'latest.pth'),'--output',str(out),'--series','loot,'+val,'--reuse-run',str(root),'--budget','200'],'post_'+label+'_v4',str(code))
root=B/'report42_compare_C_8_v2';out=B/'report42_best_C_v4'
execute(['--mode','evaluate','--run-root',str(root),'--checkpoint',str(root/'best.pth'),'--output',str(out),'--series',val,'--reuse-run',str(root),'--budget','100'],'best_C_v4',str(code))
source=O/'unregistered_real_input.ply'
shutil.copyfile('/data/maejima/data/ground/8i/loot/loot_vox10_1102.ply',source)
out=B/'report42_unregistered_ply_v4'
execute(['--mode','infer','--run-root',str(root),'--checkpoint',str(root/'latest.pth'),'--output',str(out),'--input-ply',str(source.resolve()),'--voxel-size','1.75','--peak','1023','--budget','50'],'infer_v4',str(code))
print('POST_TESTS_COMPLETE',flush=True)
