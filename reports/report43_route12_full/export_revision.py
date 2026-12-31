"""Export ONLY hash-verified saved code and small static config; no experiment caches."""
import argparse,json,hashlib,shutil
from pathlib import Path

def export(run,bundle):
 run=Path(run).resolve();bundle=Path(bundle).resolve();repo=Path(__file__).resolve().parents[2]
 if bundle.exists():raise FileExistsError(bundle)
 manifest=json.loads((run/'sources.json').read_text())
 for rel,digest in manifest.items():
  if rel=='initial_checkpoint':continue
  if hashlib.sha256((run/'source_snapshot'/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Snapshot mismatch: '+rel)
 dest=bundle/'myNet';dest.mkdir(parents=True);(bundle/'compress').symlink_to(repo.parent/'compress',target_is_directory=True)
 for rel in manifest:
  if rel=='initial_checkpoint':continue
  target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(run/'source_snapshot'/rel,target)
 # Configs under models are source inputs; NEVER copy experiments/results/**.
 for path in (repo/'models').rglob('*.json'):
  target=dest/path.relative_to(repo)
  if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
 template=(repo/'reports/report42_route12_bd/runtime_entry_template.txt').read_text()
 (dest/'runtime_entry.py').write_text(template.replace('__SOURCE_RUN__',str(run)))
 (dest/'export_receipt.json').write_text(json.dumps(dict(source_run=str(run),files=len(manifest),source_guard='unchanged',experimental_cache_copied=False),indent=2))
 return dest
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args();print(export(a.run,a.output))
