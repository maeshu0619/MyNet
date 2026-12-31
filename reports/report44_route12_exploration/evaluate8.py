"""Greedy development evaluation of all three completed 8-curve learners."""
import concurrent.futures,json,time,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
CODE=BASE/'report44_comparison_code/myNet';PY='/home/maejima/miniconda3/envs/myOA/bin/python'
DEVELOPMENT='development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df'
def one(e):
    root=BASE/f'report44_e{e}_joint_cpu';output=BASE/f'report44_e{e}_development8_cpu'
    cmd=[PY,'-B',str(CODE/'runtime_exploration.py'),'--run-root',str(root),'--mode','evaluate',
        '--checkpoint',str(root/'curve_000008.pth'),'--cpu-diagnostic','--series',DEVELOPMENT,
        '--output',str(output),'--budget','240']
    for name in ['report43_cpu_development_initial','report44_initial_cpu_v2',root.name]:cmd+=['--reuse-run',str(BASE/name)]
    (OUT/f'development8_e{e}_command.json').write_text(json.dumps(cmd,indent=2))
    tick=time.monotonic()
    with (OUT/f'development8_e{e}.log').open('x') as f:r=subprocess.run(cmd,cwd=str(CODE),stdout=f,stderr=subprocess.STDOUT)
    return dict(epsilon=e/100,exit_code=r.returncode,seconds=time.monotonic()-tick,output=str(output))
def main():
    deadline=time.monotonic()+10800;manifest=OUT/'cohort_to8_saved.json'
    results=[];pending={26,45,60};running={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        while pending or running:
            try:values=json.loads(manifest.read_text())
            except (OSError,json.JSONDecodeError):values=[]
            for e in sorted(pending):
                completed=next((v for v in values if v['label']==f'e{e}_joint'),None)
                if completed is None or len(running)>=2:continue
                if completed.get('exit_code',0)!=0:raise RuntimeError('Training failed; do not evaluate a partial checkpoint')
                if not (BASE/f'report44_e{e}_joint_cpu/curve_000008.pth').is_file():raise FileNotFoundError('Completed eight-curve checkpoint missing')
                running[pool.submit(one,e)]=e;pending.remove(e)
            for f in list(running):
                if not f.done():continue
                value=f.result();del running[f]
                results.append(value);(OUT/'development8_jobs.json').write_text(json.dumps(results,indent=2));print(value,flush=True)
            if time.monotonic()>deadline:raise TimeoutError('Bounded evaluation deadline')
            if pending or running:time.sleep(5)
    assert all(r['exit_code']==0 for r in results)
if __name__=='__main__':main()
