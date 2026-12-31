"""Create a NEW source-only submission bundle; never delete server assets."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];REPORT=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output must be NEW')
    if REPO in a.output.resolve().parents:p.error('Put the bundle outside the repository; do not recursively include it')
    from experiments.route12.full_run import source_manifest
    sources=[REPO/k for k in source_manifest()]
    sources+=[p for p in REPORT.iterdir() if p.is_file() and p.suffix in ('.py','.md')]
    sources+=[REPORT/'02_issue_plan.csv',REPO/'README.md']
    sources+=list((REPO/'experiments/route12').glob('*README*.md'))
    sources+=[REPORT/name for name in ['submission_verification.json','issue_counts.json','review_provenance.json',
        'submission_environment_main.json','submission_environment_codec.json','submission_timing.json','submission_integrity.json',
        'best_selection_replay.json','all_development_summary.json','all_development_frames.csv',
        'prospective_protocol.json','width_protocol.json','extension32_decision.json','benchmark_manifest.json']]
    for folder in ['plots','rd_plots']:
        sources+=[p for p in (REPORT/folder).glob('*') if p.suffix in ('.png','.svg')]
    sources+=list((REPO/'reports/report43_route12_full').glob('*.md'))
    # Reports helpers imported by standalone export/analysis remain source only.
    sources+=[p for p in (REPO/'reports/report43_route12_full').glob('*.py')]
    files={str(p.relative_to(REPO)):p for p in sources if p.is_file()}
    a.output.mkdir(parents=True,exist_ok=False);manifest={}
    for relative,path in sorted(files.items()):
        target=a.output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        manifest[relative]=hashlib.sha256(target.read_bytes()).hexdigest()
    for label in ['e26_8','e45_8','e60_8','e26_16']:
        for name in ['rd_points.csv','bd_results.json','manifest.json']:
            source=Path('/data/maejima/log/independent_experiments')/('report44_rd_'+label)/name
            if not source.exists():raise FileNotFoundError(source)
            relative='reports/report44_route12_exploration/rd_data/'+label+'/'+name
            target=a.output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            manifest[relative]=hashlib.sha256(target.read_bytes()).hexdigest()
    (a.output/'SUBMISSION_MANIFEST.json').write_text(json.dumps(dict(files=manifest,
        excluded=['weights','datasets','actual_cache','raw training logs','Git history','third-party binaries'],
        note='Source bundle only; assets/rights/third-party environment qualification remain explicit.'),indent=2))
    print('SOURCE_BUNDLE',a.output.resolve(),'files',len(manifest))
if __name__=='__main__':main()
