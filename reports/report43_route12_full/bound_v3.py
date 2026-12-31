"""Bound ONLY our diagnostic v3 after its first fully checkpointed curve."""
import os,signal,time,json
from pathlib import Path
pid=3199075;root=Path('/data/maejima/log/independent_experiments/report43_cpu_full_v3')
while Path('/proc/'+str(pid)).exists():
 command=Path('/proc/'+str(pid)+'/cmdline').read_bytes()
 if str(root).encode() not in command:raise RuntimeError('PID ownership changed')
 p=root/'history.json'
 if p.exists() and len(json.loads(p.read_text()))>=1:
  os.kill(pid,signal.SIGINT)
  Path(__file__).with_suffix('.json').write_text(json.dumps(dict(pid=pid,root=str(root),reason='Our prototype bounded after first checkpoint; conditional selection-credit correction uses new revision',user_training_touched=False),indent=2));break
 time.sleep(1)
