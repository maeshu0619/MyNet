"""Evidence-gated, bounded epsilon .26 continuation and matched fixed control."""
import json,concurrent.futures,subprocess,time,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
BASE=Path('/data/maejima/log/independent_experiments');CODE=BASE/'report44_comparison_code/myNet'
def one(kind):
    command=json.loads((OUT/f'e26_{kind}_to8_saved_command.json').read_text())
    command[command.index('--curves')+1]='16';command[command.index('--budget')+1]='800'
    (OUT/f'e26_{kind}_to16_saved_command.json').write_text(json.dumps(command,indent=2))
    start=time.monotonic()
    with (OUT/f'e26_{kind}_to16_saved.log').open('x') as f:r=subprocess.run(command,cwd=str(CODE),stdout=f,stderr=subprocess.STDOUT)
    return dict(kind=kind,exit_code=r.returncode,seconds=time.monotonic()-start)
def main():
    json.loads((OUT/'extension16_decision.json').read_text())
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(one,k) for k in ['joint','none']]):
            results.append(f.result());(OUT/'extension16_jobs.json').write_text(json.dumps(results,indent=2));print(results[-1],flush=True)
    assert all(x['exit_code']==0 for x in results)
    command=json.loads((OUT/'development8_e26_command.json').read_text())
    command[command.index('--checkpoint')+1]=str(BASE/'report44_e26_joint_cpu/curve_000016.pth')
    command[command.index('--output')+1]=str(BASE/'report44_e26_development16_cpu')
    (OUT/'development16_e26_command.json').write_text(json.dumps(command,indent=2))
    start=time.monotonic()
    with (OUT/'development16_e26.log').open('x') as f:r=subprocess.run(command,cwd=str(CODE),stdout=f,stderr=subprocess.STDOUT)
    (OUT/'development16_jobs.json').write_text(json.dumps(dict(exit_code=r.returncode,seconds=time.monotonic()-start),indent=2))
    assert r.returncode==0
    print('Selected16 and greedy development complete. No automatic32.',flush=True)
if __name__=='__main__':main()
