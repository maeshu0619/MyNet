"""Plot recorded curves and paired frozen controls; no interpolated BD values."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from PIL import Image
OUT=Path(__file__).resolve().parent
BASE=Path('/data/maejima/log/independent_experiments')
def main():
 data=json.loads((OUT/'training_comparison.json').read_text());pairs=json.loads((OUT/'same_epsilon_pairs.json').read_text());dest=OUT/'plots';dest.mkdir(exist_ok=True)
 colors={26:'tab:blue',45:'tab:orange',60:'tab:green'}
 for field,name,label in [('j_bd','training_bd','Exploratory nine-point J_BD (%)'),('delta_initial_greedy_j','centered_training','J_BD minus same-frame initial greedy (%)')]:
  fig,ax=plt.subplots(figsize=(10,5))
  for e in (26,45,60):
   for kind,style in [('joint','-'),('none','--')]:
    values=data.get(f'{e}_{kind}');
    if not values:continue
    rows=values['curve_metrics'] if field=='j_bd' else values['frame_centered_curve_metrics']
    ax.plot([r['curve']*9 for r in rows],[r[field] for r in rows],style,marker='.',color=colors[e],label=f'epsilon0={e/100:.2f} {kind}')
  ax.set_xlabel('Training Step (9 per completed curve)');ax.set_ylabel(label);ax.legend();fig.tight_layout();fig.savefig(dest/(name+'.png'));plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5))
 for e in (26,45,60):
  rows=[p for p in pairs if p['epsilon_initial']==e/100]
  ax.plot([p['curve']*9 for p in rows],[p['delta_j'] for p in rows],'.-',color=colors[e],label=f'epsilon0={e/100:.2f}')
 ax.axhline(0,color='gray',linewidth=1);ax.set_xlabel('Training Step');ax.set_ylabel('Trained pre-update J minus frozen theta0 J (same epsilon)');ax.legend();fig.tight_layout();fig.savefig(dest/'same_epsilon_learning.png');plt.close(fig)
 fig,axes=plt.subplots(2,1,figsize=(10,7))
 for e in (26,45,60):
  rows=data.get(f'{e}_joint',{}).get('curve_metrics',[])
  axes[0].plot([r['training_step'] for r in rows],[r['epsilon'] for r in rows],'.-',color=colors[e],label=str(e/100))
  axes[1].plot([r['training_step'] for r in rows],[r['temperature'] for r in rows],'.-',color=colors[e],label=str(e/100))
 axes[0].set_ylabel('epsilon');axes[1].set_ylabel('common base temperature');axes[1].set_xlabel('Training Step');axes[0].legend();fig.tight_layout();fig.savefig(dest/'schedule.png');plt.close(fig)
 for field,label in [('pg_loss','BD policy-gradient optimization loss'),('updated','Parameter elements actually updated'),('scorer_loss','Scorer supervised loss')]:
  fig,ax=plt.subplots(figsize=(10,5))
  for e in (26,45,60):
   rows=data.get(f'{e}_joint',{}).get('curve_metrics',[])
   ax.plot([r['training_step'] for r in rows],[r[field] for r in rows],'.-',color=colors[e],label=str(e/100))
  ax.set_xlabel('Training Step');ax.set_ylabel(label);ax.legend();fig.tight_layout();fig.savefig(dest/(field+'.png'));plt.close(fig)
 initial_path=BASE/'report44_development_initial_saved_cpu/evaluation.json'
 if initial_path.exists():
  initial=json.loads(initial_path.read_text())
  for field,label in [('d1','Greedy development D1 BD-rate (%)'),('d2','Greedy development D2 BD-rate (%)'),('j_bd','Greedy development J_BD (%)')]:
   fig,ax=plt.subplots(figsize=(10,5))
   for e in (26,45,60):
    steps=[0];values=[initial[field]]
    for n in (8,16,32):
     p=BASE/f'report44_e{e}_development{n}_cpu/evaluation.json'
     if p.exists():steps.append(n*9);values.append(json.loads(p.read_text())[field])
    ax.plot(steps,values,'.-',color=colors[e],label=str(e/100))
   ax.axhline(initial[field],color='gray',linestyle=':');ax.set_xlabel('Training Step (only actual evaluation positions)');ax.set_ylabel(label);ax.legend();fig.tight_layout();fig.savefig(dest/('development_'+field+'.png'));plt.close(fig)
 verified=[]
 for p in dest.glob('*.png'):
  with Image.open(p) as image:image.verify()
  verified.append(str(p))
 (OUT/'plot_receipt.json').write_text(json.dumps(dict(verified=verified,note='No smoothing/imputation. Mixed-frame raw costs are accompanied by centered and matched-control plots.'),indent=2))
if __name__=='__main__':main()
