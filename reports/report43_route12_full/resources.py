"""Sample only our independent Report43 diagnostics and their subprocesses."""
import os,time,json,sys,subprocess
from pathlib import Path
out=Path(__file__).parent;started=time.time();peaks={};count=0
try:
 with (out/'resource_samples.jsonl').open('a',buffering=1) as log:
  while time.time()-started<3600:
   table={};roots={}
   for d in Path('/proc').glob('[0-9]*'):
    try:
     args=(d/'cmdline').read_bytes().decode(errors='replace').split('\0');status=(d/'status').read_text()
     ppid=int(next(x.split(':')[1] for x in status.splitlines() if x.startswith('PPid:')))
     rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))
     table[int(d.name)]=(ppid,rss,args)
     if args and 'python' in args[0] and '--run-root' in args and any('/independent_experiments/report43_' in v for v in args):
      key=args[args.index('--output')+1] if '--output' in args else args[args.index('--run-root')+1];roots[int(d.name)]=key
    except (OSError,ValueError,StopIteration):pass
   ownership=dict(roots)
   for _ in range(5):
    for pid,(parent,rss,args) in table.items():
     if parent in ownership:ownership.setdefault(pid,ownership[parent])
   sums={}
   for pid,key in ownership.items():
    if pid in table:sums[key]=sums.get(key,0)+table[pid][1]/1024
   for key,value in sums.items():peaks[key]=max(peaks.get(key,0),value)
   data=dict(unix_time=time.time(),elapsed=time.time()-started,rss_mib_with_children=sums,load_average=os.getloadavg())
   if count%5==0:
    try:
     raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
     data['our_gpu_processes']=[line for line in raw.splitlines() if int(line.split(',')[0]) in ownership]
    except Exception as e:data['gpu_query_error']=str(e)
   log.write(json.dumps(data)+'\n');count+=1
   (out/'resource_peaks.json').write_text(json.dumps(dict(sample_count=count,peak_process_tree_rss_mib=peaks,scope='sampled process RSS, not summed CUDA memory; OS sharing/allocator effects apply'),indent=2))
   time.sleep(2)
except KeyboardInterrupt:pass
