"""Reuse saved decoded clouds to verify native metric parallelism, no encoding."""
import argparse,json,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.bdrate.metrics import parse_pc_error


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--command',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    command=json.loads(a.command.read_text());rows=[]
    for threads in (1,2,4):
        cmd=[('--nbThreads='+str(threads)) if s.startswith('--nbThreads=') else s for s in command]
        start=time.perf_counter();r=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=300)
        values=parse_pc_error(r.stdout,True)
        (a.out/('threads_%s.stdout'%threads)).write_text(r.stdout)
        row=dict(threads=threads,seconds=time.perf_counter()-start,values=values)
        rows.append(row);print(json.dumps(row),flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(measurements=rows,metric_values_exact=all(r['values']==rows[0]['values'] for r in rows)),indent=2))

if __name__=='__main__':main()
