"""Export the ACTUAL materialized training body without opening a Run/Codec."""
import argparse,builtins,hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


class Captured(BaseException):pass


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--entry',choices=['guarded','final','batched'],default='guarded');a=parser.parse_args()
    from reports.report46_route12_final import formal,entry
    import importlib
    selected=importlib.import_module('reports.report48_route12_elite.train_'+a.entry)
    # Install the same adapters as the public entry; prevent execution itself.
    with patch.object(formal,'main',lambda argv:0):
        selected.main(['--run-root','/tmp/report48_source_export_never_created','--diagnostic','--series','loot'])
    original_compile=builtins.compile;captured={}
    def compile_code(source,filename,*args,**kwargs):
        if filename==str(Path(entry.__file__).resolve())+':materialized':
            captured['source']=source;raise Captured()
        return original_compile(source,filename,*args,**kwargs)
    try:
        with patch.object(builtins,'compile',compile_code):
            entry.main(['--run-root','/tmp/report48_source_export_never_created','--series','loot'])
    except Captured:pass
    if 'source'not in captured:raise RuntimeError('Materialized execution source was not captured')
    source=captured['source'];a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'effective_training_body.py').write_text(source)
    result=dict(sha256=hashlib.sha256(source.encode()).hexdigest(),new_actual=0,new_runs=0,
        contains_historical_initial_torch_load='torch.load(ORIGINAL' in source,
        contains_fresh_factory='ScratchModels(corpus,a.seed)'in source,
        contains_replay='elite.after_curve'in source,
        purpose='Auditable actual function body, not a standalone alternative CLI. Globals/helpers are the sealed source modules. '
                'Legacy Corpus metadata/copy dependencies remain disclosed; this does not certify a clean environment.')
    (a.output/'receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
