"""Compact evidence export; never rewrite a Run or mix train/development means."""
import hashlib,json,statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=Path('/data/maejima/log/20270102/MyNet_train')
EVAL=Path('/data/maejima/log/independent_experiments')

def read(p):return json.loads(p.read_text())
def summary(s):return {k:s.get(k)for k in ('series','curve','training_step','d1','d2','j_bd','pchip','valid','seconds','update_seconds','new_actual','trainable','updated','optimizer_updates','pg_optimizer_updates','replay_optimizer_updates','main_peak_rss_mib')}

def main():
    runs={}
    for name in ('015335','015439','020508','003312','064557','065831','070715','072203','072916','073239'):
        root=BASE/name
        if not root.exists():continue
        rows=[]
        for path in sorted(root.glob('curve_*.json')):
            d=read(path)['summary'];rows.append(summary(d))
        if not rows:continue
        runs[name]=dict(root=str(root),native_contract=read(root/'runtime_guard.json')['native_contract'],
            curves=rows,budget=read(root/'actual_budget.json'),
            mean_exploration_d1=statistics.mean(x['d1']for x in rows),mean_exploration_d2=statistics.mean(x['d2']for x in rows),
            mean_exploration_j=statistics.mean(x['j_bd']for x in rows),
            mean_cycle_seconds=statistics.mean(x['update_seconds']for x in rows),
            mean_collection_seconds=statistics.mean(x['seconds']for x in rows),
            mean_post_collection_seconds=statistics.mean(x['update_seconds']-x['seconds']for x in rows),
            timing_definition='update_seconds begins BEFORE collect; do NOT add seconds again. Excludes subsequent plotting/checkpoint overhead and initialization/GPU-lock wait.')
    evaluations={}
    for folder in ('report48_pg_control_greedy2','report48_guarded_greedy2_dev4','report48_gpu_greedy2','report48_final_initial_dev4','report48_final_greedy2','report48_batched_greedy2'):
        root=EVAL/folder;rows=[]
        for path in sorted(root.glob('evaluation_*.json')):
            d=read(path);rows.append(summary(d['summary']))
        if not rows and (root/'evaluation.json').exists():rows=[summary(x)for x in read(root/'evaluation.json')['series']]
        dev=[x for x in rows if x['series'].startswith('development/')];train=[x for x in rows if not x['series'].startswith('development/')]
        evaluations[folder]=dict(training=train,development=dev,development_four_mean={k:statistics.mean(x[k]for x in dev)for k in ('d1','d2','j_bd')}if len(dev)==4 else None,
            complete_development_four=len(dev)==4,raw_root=str(root))
    result=dict(runs=runs,evaluations=evaluations,scope='Every backend/revision stays separate. Exploration means are not greedy Validation. Train loot is excluded from development means.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v['development_four_mean']for k,v in evaluations.items()},indent=2))

if __name__=='__main__':main()
