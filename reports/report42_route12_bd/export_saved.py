"""Export immutable saved code into a new bundle; no guard is bypassed."""
import json,hashlib,shutil
from pathlib import Path

def export(run,bundle):
 run=Path(run);bundle=Path(bundle);repo=Path(__file__).resolve().parents[2]
 if bundle.exists():raise FileExistsError(bundle)
 dest=bundle/'myNet';dest.mkdir(parents=True)
 (bundle/'compress').symlink_to(repo.parent/'compress',target_is_directory=True)
 manifest=json.loads((run/'sources.json').read_text())
 for relative,expected in manifest.items():
  if relative=='initial_checkpoint':continue
  src=run/'source_snapshot'/relative
  if hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError('Snapshot hash mismatch: '+relative)
  target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
 # Non-code static configuration remains from the unchanged local environment.
 for folder in ('models','experiments','utils'):
  for src in (repo/folder).rglob('*.json'):
   if not src.is_file():continue
   target=dest/src.relative_to(repo)
   if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
 return dest
if __name__=='__main__':
 import sys
 print(export(sys.argv[1],sys.argv[2]))
