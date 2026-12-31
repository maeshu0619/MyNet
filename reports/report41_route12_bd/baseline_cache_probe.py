import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from experiments.route12.cpu_diagnostic import Corpus,factory
from experiments.route10.data import Corpus as Base
from experiments.route12.integrated_training import install_reuse
Base.__init__.__kwdefaults__['worker_factory']=factory
class Reuse(Corpus):
 def native_curve(self,name):
  install_reuse(self.envs.get(self.records[name]));return super().native_curve(name)
t=time.perf_counter();root=Path('/data/maejima/log/independent_experiments/report41_cpu_baseline_cache');c=Reuse(root,1,[Path('/data/maejima/log/independent_experiments/report41_cpu_curve_v5'),Path('/data/maejima/log/independent_experiments/report41_cpu_curve_v4')])
try:
 rows=c.native_curve('loot');r=dict(seconds=time.perf_counter()-t,new_actual=c.budget.used,rows=[{k:x[k] for k in ('voxel_size','bits','d1_psnr','d2_psnr','native_contract')} for x in rows]);Path('reports/report41_route12_bd/baseline_cache_probe.json').write_text(json.dumps(r,indent=2));print('cache probe',r['seconds'],r['new_actual'],len(rows))
finally:c.close()
