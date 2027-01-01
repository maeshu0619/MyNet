"""Save completed development selection and asset checks; never edit a Run."""
import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO))
from experiments.route12.bd_control import admissible
EVAL=Path('/data/maejima/log/independent_experiments')
RUN=Path('/data/maejima/log/20270101/MyNet_train/165701')


def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):
    with (ROOT/name).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False)


def main():
    initial_path=EVAL/'report47_cpu_dev4_initial/evaluation.json'
    initial=read(initial_path);best=initial;selected=None;candidates=[]
    for step in (4,8):
        path=EVAL/('report47_broad_cpu_dev4_after%d'%step)/'evaluation.json'
        value=read(path);checkpoint=RUN/('curve_%06d.pth'%step)
        item=dict(curve=step,training_step=9*step,path=str(path),sha256=digest(path),
            checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
            **{k:value[k] for k in ('valid','d1','d2','j_bd')})
        item['both_non_degraded_vs_initial']=value['valid'] and admissible(initial,value)
        item['selected_when_seen']=item['both_non_degraded_vs_initial'] and value['j_bd']<best['j_bd']-1e-8
        if item['selected_when_seen']:best=value;selected=item
        candidates.append(item)
    save('development_selection.json',dict(initial=str(initial_path),initial_sha256=digest(initial_path),
        candidates=candidates,selected=selected,
        rule='valid; both axes non-degraded versus fresh initial; smallest mean per-frame J_BD; earlier checkpoint wins ties',
        scope='Separate development selection only. No Test used. No Run checkpoint/history overwritten. '
              'Run best.pth remains initial because its automatic Validation was disabled.'))
    protected=read(ROOT/'protected_sources_before.json')
    changed=[name for name,sha in protected.items() if not (REPO/name).is_file() or digest(REPO/name)!=sha]
    assets=read(ROOT/'protected_assets_after.json')
    checks=[dict(source=r['source'],matches=digest(Path(r['source']))==r['expected'])
            for r in assets['assets']+assets.get('additional_assets',[])]
    syntax=[]
    for path in sorted(ROOT.glob('*.py')):
        compile(path.read_bytes(),str(path),'exec');syntax.append(dict(file=str(path.relative_to(REPO)),sha256=digest(path)))
    save('final_integrity.json',dict(protected_source_count=len(protected),changed=changed,
        all_sources_unchanged=not changed,legacy_assets=checks,all_assets_unchanged=all(r['matches'] for r in checks),
        new_python_syntax_checked=syntax))
    table=list(csv.DictReader((ROOT/'02_issue_plan.csv').open()))
    assert len(table)==97 and len({r['指摘番号']for r in table})==97
    relevant={'C3','C4','C5','C6','No.1','No.2','No.3','No.4','No.20','No.21','No.47','No.56','No.57'}
    # Preserve every original quote, page locator, and unresolved status.
    for row in table:
        if row['指摘番号'] in relevant:
            row['Report47_evidence'] += '; results_final/measurements.json; development_selection.json; broad8_candidate_audit.json; runtime_equivalence.json（高速CPUの完了時のみ有効）'
            row['Report47_remaining'] += '; 未学習初期からのCPU開発改善と旧約−4%到達を区別。Scorerの見逃しと大勾配、正式hybrid・独立Test・長期収束は未完。'
    with (ROOT/'02_issue_plan.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print(json.dumps(dict(selected=selected,unchanged=not changed,syntax_files=len(syntax)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
