"""Export a NEW source-only bundle, without modifying or publishing old assets."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    repo=Path(__file__).resolve().parents[2];report=Path(__file__).resolve().parent
    if a.output.exists() or repo in a.output.resolve().parents:p.error('Choose a NEW destination outside the repository')
    from experiments.route12.full_run import source_manifest
    files={str(path.relative_to(repo)):path for path in [repo/k for k in source_manifest()]}
    for folder in ['report43_route12_full','report44_route12_exploration','report46_route12_final']:
        for path in (repo/'reports'/folder).glob('*'):
            if path.is_file() and path.suffix in ('.py','.md','.csv','.json','.png'):
                files[str(path.relative_to(repo))]=path
    for path in (repo/'experiments/route12').glob('*README*.md'):files[str(path.relative_to(repo))]=path
    files['README.md']=repo/'README.md';a.output.mkdir(parents=True,exist_ok=False);manifest={}
    for name,path in sorted(files.items()):
        out=a.output/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
        manifest[name]=hashlib.sha256(out.read_bytes()).hexdigest()
    (a.output/'SUBMISSION_MANIFEST.json').write_text(json.dumps(dict(files=manifest,
        excluded=['Checkpoints','datasets','Codec binaries','actual_cache','Git history'],
        unresolved='Third-party assets/weights licenses and complete portability are not implied by this bundle.'),indent=2))
    print(a.output.resolve(),len(manifest))

if __name__=='__main__':main()
