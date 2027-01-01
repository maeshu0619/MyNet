"""New read-only evaluation source; never writes the training Run."""
import argparse,hashlib,json,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',default='curve_000002.pth');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);receipt={}
    for name in ('config.json','submission.json','sources.json','runtime_guard.json','fresh_initialization.json','split.json','initial.pth',a.checkpoint):
        if name in receipt:continue
        source=a.source/name;shutil.copy2(source,a.output/name)
        receipt[name]=hashlib.sha256(source.read_bytes()).hexdigest()
        assert hashlib.sha256((a.output/name).read_bytes()).hexdigest()==receipt[name]
    (a.output/'analysis_clone.json').write_text(json.dumps(dict(source=str(a.source.resolve()),copied_sha256=receipt,
        scope='Evaluation only, no optimizer update or replay bank copied; original Run untouched'),indent=2))

if __name__=='__main__':main()
