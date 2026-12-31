"""Read-only Report43/44 full-BD history -> nine submission PNGs in a NEW folder."""
import argparse,copy,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from reports.report44_route12_exploration.formal_monitor import render,action_counts
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output must be NEW; existing run/logs are never overwritten')
    rows=copy.deepcopy(json.loads((a.run_root/'history.json').read_text()))
    for r in rows:
        if not {'curve','training_step','optimization_loss','pg_loss','j_bd'}<=r.keys():p.error('This is not a full-BD curve history; do not relabel another loss')
        file=a.run_root/f"curve_{r['curve']:06d}.json"
        if 'action_counts' not in r and file.exists():r['action_counts']=action_counts(json.loads(file.read_text())['points'])
    validations=json.loads((a.run_root/'validation_history.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False);render(a.output,rows,validations)
    print('REPLOTTED',a.output.resolve(),'episodes',len(rows),'without Codec/training or modifying source logs')
if __name__=='__main__':main()
