from pathlib import Path
import sys,time,json,hashlib
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch
from experiments.route12.joint_fixed_cache import cached_corpus
from experiments.route12.cpu_diagnostic import Corpus,factory
from experiments.route10.data import Corpus as Base
from experiments.route9_rd_explore.run import get_grid
Base.__init__.__kwdefaults__['worker_factory']=factory
root=Path('/data/maejima/log/independent_experiments/report38_fixed_observation_probe');root.mkdir(exist_ok=True)
c=cached_corpus(Corpus)(root,96,[Path('/data/maejima/log/independent_experiments/report37_joint_cpu4'),Path('/data/maejima/log/independent_experiments/report37_coverage4')])
try:
 env=c.environment('loot');q=1.75;times=[];results=[]
 for i in range(2):
  env.inputs_ready.clear();tick=time.perf_counter();env.prepare(q);times.append(time.perf_counter()-tick)
  results.append(dict(features=env.inp['context'].tolist(),grid=hashlib.sha256(env.grid.tobytes()).hexdigest(),prune=hashlib.sha256(env.pruned.tobytes()).hexdigest(),plan_add=env.observation_plans[q].add.tolist(),plan_remove=env.observation_plans[q].remove.tolist(),bits=env.initial['prune']['bits']))
 out=dict(times=times,equal=results[0]==results[1],hit=env.last_observation_profile.get('fixed_observation_cache_hit'),scope='same input/weights/backend, exact repeated observation after inputs_ready eviction; not full train Step benchmark',reduction=1-times[1]/times[0])
 Path('reports/report38_route12/fixed_cache_probe.json').write_text(json.dumps(out,indent=2));print(out)
finally:c.close()
