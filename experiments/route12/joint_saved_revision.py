"""Export a run's saved joint revision into a NEW isolated source tree.
Does not modify or restart the run; never bypasses its source hash check.
"""
import argparse,json,hashlib,shutil
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output-code',type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[2];bundle=a.output_code.resolve()
 if bundle.exists():raise FileExistsError(bundle)
 manifest=json.loads((a.run_root/'source_manifest.json').read_text())
 for relative,expected in manifest.items():
  source=a.run_root/'source_snapshot'/relative
  if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise ValueError('Saved revision hash mismatch: '+relative)
 bundle.mkdir(parents=True);dest=bundle/'myNet';dest.mkdir()
 # Preserve the sibling layout used by the unchanged Native worker.
 (bundle/'compress').symlink_to(root.parent/'compress',target_is_directory=True)
 for folder in ('models','utils','experiments'):
  for f in (root/folder).rglob('*'):
   if f.is_file() and '__pycache__' not in f.parts and f.suffix in ('.py','.json','.yaml','.yml'):
    target=dest/f.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target)
 for f in root.glob('*.py'):shutil.copyfile(f,dest/f.name)
 for relative in manifest:
  target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.run_root/'source_snapshot'/relative,target)
 (dest/'saved_revision_export.json').write_text(json.dumps(dict(run=str(a.run_root.resolve()),sources=manifest),indent=2))
 print('Exported saved code only; run was not restarted:',dest)
if __name__=='__main__':main()
