"""Saved-telemetry serialization only: not a Network speed benchmark."""
from pathlib import Path
import sys,json,time,tempfile,statistics
sys.path.insert(0,str(Path.cwd()))
import torch
from experiments.route12.joint_storage import event_file,append_csv
from experiments.route10.monitor import save_csv
sample=json.loads(Path('reports/report37_route12_joint/coverage_updates.json').read_text())['history'][-1]
results=[]
with tempfile.TemporaryDirectory() as folder:
 root=Path(folder)
 for n in (100,1000):
  history=[dict(sample,step=i+1) for i in range(n)]
  row=dict(sample,step=n+1);raw=event_file(root,row)
  times={'legacy':[],'journal':[]}
  for i in range(5):
   t=time.perf_counter();torch.save({'history':history},root/'old.pth');save_csv(root/'old.csv',history);times['legacy'].append(time.perf_counter()-t)
   t=time.perf_counter();torch.save({'history_files':[raw]*n},root/'new.pth');append_csv(root/'new.csv',row);times['journal'].append(time.perf_counter()-t)
  results.append(dict(rows=n,measurement='serialization only, repeated historical telemetry fixture',**{k:dict(mean=statistics.mean(v),median=statistics.median(v),p95=sorted(v)[-1]) for k,v in times.items()},old_bytes=(root/'old.pth').stat().st_size,new_bytes=(root/'new.pth').stat().st_size))
Path('reports/report38_route12/io_benchmark.json').write_text(json.dumps(results,indent=2));print(results)
