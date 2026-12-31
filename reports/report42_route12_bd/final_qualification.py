import sys,subprocess,time,json
from pathlib import Path
O=Path(__file__).parent
results=[]
for file in ('qualify18_current.py','resume_check_current.py'):
 args=[sys.executable,'-B',str(O/file)];start=time.monotonic();samples=[]
 with (O/(file+'.log')).open('w') as log:
  proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
  while proc.poll() is None:
   sample=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
   samples.append(dict(seconds=time.monotonic()-start,device=sample.stdout.strip()))
   time.sleep(2)
 results.append(dict(file=file,args=args,returncode=proc.returncode,seconds=time.monotonic()-start,gpu_samples=samples))
 (O/'latest_qualification_processes.json').write_text(json.dumps(results,indent=2))
 if proc.returncode:raise RuntimeError(file+' failed; inspect log')
