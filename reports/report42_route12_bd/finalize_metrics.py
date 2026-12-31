"""Read-only aggregation, real validation plots and explicit time estimates."""
from pathlib import Path
import json,csv,math,hashlib
import numpy as np
O=Path(__file__).parent;B=Path('/data/maejima/log/independent_experiments')
x=json.loads((O/'full_development.json').read_text());initial=x['initial'];latest=x['latest']
selection=dict(initial={k:initial[k] for k in ('d1','d2','j_bd')},candidate={k:latest[k] for k in ('d1','d2','j_bd')},both_axes_nondegraded=latest['d1']<=initial['d1']+1e-8 and latest['d2']<=initial['d2']+1e-8,integrated_improved=latest['j_bd']<initial['j_bd']-1e-8)
selection['eligible']=selection['both_axes_nondegraded'] and selection['integrated_improved'];selection['retained']='initial';selection['pilot_best_is_not_full_development_best']=True
(O/'full_dev_selection_check.json').write_text(json.dumps(selection,indent=2))
rows=[]
for label in ('initial','latest'):
 for s in x[label]['series']:
  rows.append(dict(model=label,series=s['series'],d1=s['d1'],d2=s['d2'],j_bd=s['j_bd'],pchip_d1=s['pchip'][0],pchip_d2=s['pchip'][1]))
with (O/'full_development.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
validation_seconds=sum(s['seconds'] for s in latest['series'])
where=[r['seconds'] for r in json.loads((B/'report42_compare_C_8_v2/history.json').read_text())]
fixed=[r['seconds'] for r in json.loads((B/'report42_preview_pair_consumer/history.json').read_text())]
measured=dict(where_curve_mean_seconds=float(np.mean(where)),fixed_warm_preview_mean_seconds=float(np.mean(fixed)),four_frame_validation_seconds=validation_seconds,validation_interval=8)
estimates=[]
for n in (32,64,128,256,512):
 train=n*measured['where_curve_mean_seconds'];val=math.ceil(n/8)*validation_seconds
 estimates.append(dict(curves=n,training_steps=9*n,optimizer_updates=n,training_only_hours=train/3600,development_validation_hours=val/3600,training_plus_validation_hours=(train+val)/3600,planning_hours_with_50pct_margin_and_20min_initialization=1.5*(train+val)/3600+1/3))
(O/'time_estimates.json').write_text(json.dumps(dict(measured=measured,estimates=estimates,caveats=['Where/hybrid measured data, not fixed-warm 16s extrapolated to trainable observer','50pct margin and 20min initialization are explicit planning assumptions, not measurements','GPU lock waiting/other resource contention excluded','Different frames/stage4 novelty/Actual miss rates can change cost']),indent=2))
lines=['|曲線数|Training Steps|学習のみ h|開発4・8曲線ごとを加算 h|余裕50%＋初期化20分 h|','|---:|---:|---:|---:|---:|']
for r in estimates:lines.append('|{curves}|{training_steps}|{training_only_hours:.2f}|{training_plus_validation_hours:.2f}|{planning_hours_with_50pct_margin_and_20min_initialization:.2f}|'.format(**r))
(O/'time_estimates.md').write_text('\n'.join(lines)+'\n')
import sys
sys.path.insert(0,str(Path.cwd()))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from experiments.route12.safe_monitor import png
fig,axes=plt.subplots(1,3,figsize=(13,3.6))
for ax,key in zip(axes,('d1','d2','j_bd')):
 ax.scatter([0,72],[initial[key],latest[key]],c=['navy','darkred']);ax.set_xlabel('Training Step');ax.set_ylabel(key+' (%)');ax.set_title('4 development frames: measured only');ax.ticklabel_format(axis='y',useOffset=False,style='plain')
 for step,value in [(0,initial[key]),(72,latest[key])]:ax.annotate(f'{value:.7f}',(step,value),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
 ax.margins(x=.25,y=.6)
fig.tight_layout();(O/'figures').mkdir(exist_ok=True);png(fig,O/'figures/full_development_bd.png')
print('selection',selection,'time',measured)
