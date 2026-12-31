"""Wait for the three bounded CPU evaluations and produce read-only exports."""
import subprocess,time,json
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
BASE=Path('/data/maejima/log/independent_experiments')
PY='/home/maejima/miniconda3/envs/myOA/bin/python'
names=['report43_cpu_development_full8','report43_cpu_development_control8','report43_cpu_training_greedy8']
deadline=time.monotonic()+2700
while not all((BASE/name/'evaluation.json').is_file() for name in names):
    if time.monotonic()>deadline:raise TimeoutError('Bounded evaluations incomplete; no reports falsely marked complete')
    time.sleep(3)
subprocess.run([PY,'-B',str(OUT/'analyze_results.py')],cwd=str(REPO),check=True)
for label,name in [('initial','report43_cpu_development_initial'),('rb8',names[0]),('curve8',names[1]),('training8',names[2])]:
    command=[PY,'-B',str(OUT/'export_rd.py'),'--run-root',str(BASE/name),'--output',str(BASE/('report43_rd_final_'+label))]
    if label in ('rb8','curve8'):command+=['--baseline-run',str(BASE/'report43_cpu_development_initial')]
    subprocess.run(command,cwd=str(REPO),check=True)
subprocess.run([PY,'-B',str(OUT/'finalize_report.py')],cwd=str(REPO),check=True)
initial=next((BASE/'report43_cpu_full_v4').glob('initial_training_*.json'))
a=json.loads(initial.read_text())['summary'];b=json.loads((BASE/names[2]/'evaluation.json').read_text())
result=dict(initial={k:a[k] for k in ('d1','d2','j_bd')},greedy8={k:b[k] for k in ('d1','d2','j_bd')},
    delta_pp={k:b[k]-a[k] for k in ('d1','d2','j_bd')},scope='Training loot1102 greedy evaluation, same CPU contract. Distinct from development loot1152.')
(OUT/'training_greedy_comparison.json').write_text(json.dumps(result,indent=2))
with (OUT/'Report43.md').open('a') as stream:
    stream.write('\n### 訓練フレーム自身の探索なし評価\n\n`training_greedy_comparison.json`。訓練loot1102の初期→8曲線greedyは '+
        ' / '.join(f"{k}: {a[k]:.9f} → {b[k]:.9f}（差{b[k]-a[k]:+.9f}pp）" for k in ('d1','d2','j_bd'))+
        '。開発loot1152と混同しない。追加訓練ではなく保存済み8更新モデルの評価である。\n'+
        '\n全物理RD表とstrict Akima/PCHIP再計算は`/data/maejima/log/independent_experiments/report43_rd_final_{initial,rb8,curve8,training8}/`。計13曲線・234行を元の物理stream/side header/quality契約と照合した。\n')
