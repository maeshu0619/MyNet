"""After the bounded trials finish, verify and summarize; never launch more training."""
import json,time,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
def main():
    deadline=time.monotonic()+10800
    while True:
        training=json.loads((OUT/'cohort_to8_saved.json').read_text())
        path=OUT/'development8_jobs.json'
        development=json.loads(path.read_text()) if path.exists() else []
        if any(x.get('exit_code',0)!=0 for x in training+development):raise RuntimeError('Preserve failed experiment; do not report incomplete results as success')
        if len(training)==6 and len(development)==3:break
        if time.monotonic()>deadline:raise TimeoutError('Bounded experiment timeout; no automatic extension')
        time.sleep(10)
    for name in ['verify8.py','analyze.py','development.py','plot.py','write_report.py']:
        subprocess.run([sys.executable,'-B',str(OUT/name)],cwd=str(REPO),check=True)
    print('Eight-curve comparisons and greedy development summaries complete; no additional training scheduled.',flush=True)
if __name__=='__main__':main()
