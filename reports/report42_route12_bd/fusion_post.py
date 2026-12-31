import sys,json,time,subprocess
from pathlib import Path
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments');root=B/'report42_continuous2_fusion_v2'
while not (O/'real_resume_equality.json').exists():time.sleep(5)
args=[sys.executable,'-B','train.py','--test_route','12','--bd-curve-policy','--mode','evaluate','--run-root',str(root),'--checkpoint',str(root/'latest.pth'),'--series','loot,development/8i_loot_loot_vox10_1152_9f7fd7c6','--output',str(B/'report42_fusion_post_v2'),'--reuse-run',str(root),'--budget','100']
with (O/'fusion_post_v2.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
