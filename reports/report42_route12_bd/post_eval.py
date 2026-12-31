"""Independent deterministic post-training and unregistered-name PLY smoke tests."""
import json,time,sys,subprocess,shutil
from pathlib import Path
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments');py=sys.executable
while True:
 p=O/'comparison_processes_v2.json'
 if p.exists():
  runs=json.loads(p.read_text())
  if any(r['returncode'] for r in runs):raise RuntimeError('Comparison failed')
  if len(runs)==3:break
 time.sleep(5)
val='development/8i_loot_loot_vox10_1152_9f7fd7c6';results=[]
def execute(args,label):
 tick=time.time()
 with (O/(label+'.log')).open('w') as log:subprocess.run([py,'-B','train.py','--test_route','12','--bd-curve-policy']+args,stdout=log,stderr=subprocess.STDOUT,check=True)
 results.append(dict(label=label,args=args,seconds=time.time()-tick));(O/'post_eval_commands.json').write_text(json.dumps(results,indent=2))
for label in 'ABC':
 root=B/f'report42_compare_{label}_8_v2';out=B/f'report42_post_{label}_v2'
 execute(['--mode','evaluate','--run-root',str(root),'--checkpoint',str(root/'latest.pth'),'--output',str(out),'--series','loot,'+val,'--reuse-run',str(root),'--budget','200'],'post_'+label+'_v2')
root=B/'report42_compare_C_8_v2';out=B/'report42_best_C_v2'
execute(['--mode','evaluate','--run-root',str(root),'--checkpoint',str(root/'best.pth'),'--output',str(out),'--series',val,'--reuse-run',str(root),'--budget','100'],'best_C_v2')
source=O/'unregistered_real_input.ply'
shutil.copyfile('/data/maejima/data/ground/8i/loot/loot_vox10_1102.ply',source)
out=B/'report42_unregistered_ply_v2'
execute(['--mode','infer','--run-root',str(root),'--checkpoint',str(root/'latest.pth'),'--output',str(out),'--input-ply',str(source.resolve()),'--voxel-size','1.75','--peak','1023','--budget','50'],'infer_v2')
print('POST_TESTS_COMPLETE',flush=True)
