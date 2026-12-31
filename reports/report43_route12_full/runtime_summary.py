"""Existing CPU timings only; overlapping timers must not be added together."""
import json,statistics
from pathlib import Path
OUT=Path(__file__).parent
BASE=Path('/data/maejima/log/independent_experiments')
results={}
for tag,name in [('rb','report43_cpu_full_v4'),('curve','report43_cpu_curve_control')]:
    curves=[json.loads(p.read_text()) for p in sorted((BASE/name).glob('curve_*.json'))]
    totals={}
    for key in ['setup_seconds','first_seconds','observation_forward_seconds','observation_compile_seconds',
                'observation_native_seconds','candidate_features_seconds','candidate_actual_seconds','native_seconds','native_requests']:
        totals[key]=sum(sum(p.get(key,0.) for p in v['points']) for v in curves)
    collect=sum(v['summary']['seconds'] for v in curves)
    transaction=sum(v['summary']['update_seconds'] for v in curves)
    seconds=[v['summary']['update_seconds'] for v in curves]
    hits=sum(p['reused'] for v in curves for p in v['points'])
    new=sum(v['summary']['new_actual'] for v in curves)
    results[tag]=dict(completed_curves=len(curves),transaction_seconds=transaction,collect_seconds=collect,
        after_collect_seconds=transaction-collect,overlapping_timers=totals,
        new_actual=new,point_reused_counter=hits,
        point_reuse_fraction=hits/(hits+new) if hits+new else None,
        notes='CPU diagnostic, concurrent server load; first/observation/native timers overlap. after_collect includes BD credit, audit/backward/optimizer and release; not optimizer-only time.')
# Forecast excludes warm-only throughput. Validation/initialization/queue are separate.
summary=json.loads((OUT/'training_summary.json').read_text())['rb']
rate=summary['time']['with_new_actual_mean']
results['forecast']=dict(backend='cpu-diagnostic',seconds_per_curve=rate,
    scope='Conditional estimate from seven transactions with new Actual; no fresh hybrid forecast',
    curves={n:dict(training_steps=n*9,training_hours=rate*n/3600,
                  with_50_percent_contingency_hours=rate*n*1.5/3600) for n in (32,64,128,256,512)},
    excluded='Initial baseline, development validation, source loading and worker/GPU queue; measured separately')
(OUT/'runtime_summary.json').write_text(json.dumps(results,indent=2));print(results)
