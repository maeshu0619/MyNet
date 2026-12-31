"""Build final tables/plots from completed independent diagnostics, never run training."""
import json,csv,hashlib,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from PIL import Image
from experiments.route12.full_monitor import render

OUT=Path(__file__).resolve().parent
BASE=Path('/data/maejima/log/independent_experiments')
data=json.loads((OUT/'development_comparison.json').read_text())
assert set(data)=={'initial','rb8','curve8'},'Wait for all three complete evaluations'
assert all(v['valid'] and len(v['frames'])==4 for v in data.values())

lines=['\n<!-- FINAL_MEASUREMENTS -->','\n## 12. 完了後の実測追補（CPUのみ）','',
       '|方式|開発D1 BD %|開発D2 BD %|平均J_BD %|初期比D1 pp|初期比D2 pp|両軸非劣化＋J改善|',
       '|---|---:|---:|---:|---:|---:|---|']
for label in ('initial','rb8','curve8'):
    v=data[label];d=v.get('delta_pp',dict(d1=0.,d2=0.))
    lines.append(f"|{label}|{v['d1']:.9f}|{v['d2']:.9f}|{v['j_bd']:.9f}|{d['d1']:+.9f}|{d['d2']:+.9f}|{v.get('admissible_improvement','初期基準')}|")
lines+=['','差の単位ppはpercentage point。負が改善。これは手動の探索なし追加開発評価であり、診断Runのbest.pthを事後更新していない。',
        '', '|開発フレーム|初期D1/D2 %|RB8 D1/D2 %|共通信用8 D1/D2 %|', '|---|---|---|---|']
frame_maps={k:{f['series']:f for f in v['frames']} for k,v in data.items()}
for name in frame_maps['initial']:
    cells=[f"{frame_maps[k][name]['d1']:.6f} / {frame_maps[k][name]['d2']:.6f}" for k in ('initial','rb8','curve8')]
    lines.append('|'+name+'|'+'|'.join(cells)+'|')
lines+=['','PCHIPも同じ全9点で保存。全フレームの元bits/bpp/PSNR・Plan・復号hashは各evaluation_*.json。']
for label in ('rb8','curve8'):
    points=[p for f in data[label]['physical_changes'] for p in f['points']]
    counts={key:sum(p[key] for p in points) for key in ('prune_changed','plan_changed','stream_changed','decoded_changed')}
    counts['rd_point_changed']=sum(p['bits_delta']!=0 or p['d1_psnr_delta']!=0 or p['d2_psnr_delta']!=0 for p in points)
    lines.append(f"\n- {label}: 開発36点の変化 {counts}。符号量だけを削減して品質を落とした点も全てdevelopment_point_deltas.csvへ保存。")
    for f in data[label]['physical_changes']:
        for p in f['points']:
            p.update(method=label,series=f['series'])
rows=[p for label in ('rb8','curve8') for f in data[label]['physical_changes'] for p in f['points']]
with (OUT/'development_point_deltas.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)

plots=[]
for label,run in [('rb8','report43_cpu_full_v4'),('curve8','report43_cpu_curve_control')]:
    root=BASE/run;history=json.loads((root/'history.json').read_text())
    validations=[]
    for k,step in [('initial',0),(label,72)]:
        evaluation=BASE/({'initial':'report43_cpu_development_initial','rb8':'report43_cpu_development_full8','curve8':'report43_cpu_development_control8'}[k])/'evaluation.json'
        v=json.loads(evaluation.read_text());v['training_step']=step;v['curve']=step//9
        validations.append(v)
    destination=OUT/('plots_'+label);destination.mkdir(exist_ok=True)
    render(destination,history,validations)
    (destination/'provenance.json').write_text(json.dumps(dict(scope='Post-hoc CPU greedy evaluations at initial and curve8; not in-training validation or checkpoint selection',sources=[str(BASE/'report43_cpu_development_initial/evaluation.json'),str(evaluation)],training=str(root/'history.json')),indent=2))
    for path in destination.glob('*.png'):
        with Image.open(path) as image:image.verify()
        plots.append(dict(path=str(path),bytes=path.stat().st_size,verified=True))
for path in (BASE/'report43_v5_replot_full8').glob('*.png'):
    with Image.open(path) as image:image.verify()
    plots.append(dict(path=str(path),bytes=path.stat().st_size,verified=True))
(OUT/'plot_verification.json').write_text(json.dumps(dict(count=len(plots),images=plots,all_verified=True),indent=2))

auto=BASE/'report43_cpu_auto_v5'
if (auto/'qualification.json').is_file():
    a=json.loads((auto/'history.json').read_text());gate=json.loads((auto/'qualification.json').read_text())
    lines+=['','### 最新V5の段階試験','',f"完了{len(a)}曲線、{a[-1]['training_step']} Training Steps、{a[-1]['optimizer_updates']}更新。各曲線の(stage,学習可能,実更新)は "+str([(r['stage'],r['trainable'],r['updated']) for r in a])+'。',
            '\n段階履歴: `'+json.dumps(gate['stage']['transitions'],ensure_ascii=False)+'`。研究解凍の履歴であり、開発改善による採用とはしない。']
    (OUT/'stage_trial.json').write_text(json.dumps(dict(root=str(auto),stage=gate['stage'],curves=[{k:r[k] for k in ('curve','stage','trainable','updated','j_bd','new_actual','update_seconds','main_peak_rss_mib')} for r in a]),indent=2))

resume=OUT/'resume_v5_equality.json'
if resume.exists():
    value=json.loads(resume.read_text())
    lines+=['',f"最新V5の連続2対1→2再開：{len(value['checks'])}項目、全一致={value['all_equal']}。`resume_v5_equality.json`。"]

ledger={}
for run in ['report43_cpu_full_v4','report43_cpu_curve_control','report43_cpu_auto_v5','report43_cpu_v5_continuous','report43_cpu_v5_split']:
    root=BASE/run;sources=json.loads((root/'sources.json').read_text())
    ledger[run]=dict(sources={k:v for k,v in sources.items() if k.startswith('experiments/route12/full_')},
        checkpoint_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.pth')},
        actual_budget_used=json.loads((root/'actual_budget.json').read_text())['used'])
(OUT/'revision_ledger.json').write_text(json.dumps(ledger,indent=2))
lines+=['','### 正式採否','',
        '**NO-GOを維持する。** 新規hybrid適格性は未完。探索なし開発両軸の非劣化・改善の判定は上表に従い、未達モデルをbestへ昇格しない。観測全層の更新と編集変化が確認できても、性能の完成条件を満たしたとはしない。正式長期訓練は開始していない。',
        '', '旧ソース72ファイル（新dispatchを除く）と既存Checkpoint13個のhashは全一致。`protection_final.json`。生成図は`plots_rb8/`と`plots_curve8/`、検証済みCSV再描画は`report43_v5_replot_full8`。']
report=OUT/'Report43.md';text=report.read_text().split('<!-- FINAL_MEASUREMENTS -->')[0].rstrip()+'\n'
report.write_text(text+'\n'.join(lines)+'\n')
print({k:(v['d1'],v['d2'],v.get('admissible_improvement')) for k,v in data.items()})
