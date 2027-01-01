"""Independent from-scratch initialization of the existing 508102-element path.

Experimental, not performance-qualified. This entry never changes an old Run.
"""
import hashlib
import inspect
import linecache
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reports.report46_route12_final import entry, formal, formal_runtime
from reports.report47_route12_scratch.initialization import FreshModels, fresh_observer, receipt, save_receipt, same_state_tensor


def install():
    formal_runtime.install()
    source = inspect.getsource(entry.BASE)
    replacements = [
        ("sources = source_manifest(); sources['initial_checkpoint'] = sha256(ORIGINAL)",
         "sources = source_manifest(); sources['initial_checkpoint'] = 'scratch-v1/seed=' + str(a.seed)"),
        ("corpus.load_observer()\n            atomic_json(root/'provenance.json',dict(initial_edit_checkpoint=str(ORIGINAL),initial_edit_sha256=sha256(ORIGINAL),\n                observer_sha256=sha256(root/'protected/observations_42.pth'),native_contract=corpus.worker.contract,",
         "corpus.load_observer = lambda: scratch_observer(corpus,a.seed)\n            corpus.load_observer()\n            atomic_json(root/'provenance.json',dict(initial_edit_checkpoint=None,initial_edit_sha256=None,\n                observer_sha256=None,initialization='scratch-v1',native_contract=corpus.worker.contract,"),
        ("model=Models(corpus,torch.load(ORIGINAL,map_location='cpu'))\n            model.second['actor']=ContextActor.inherit(model.second['actor'],True)",
         "model=ScratchModels(corpus,a.seed)\n            scratch_save_receipt(root/'fresh_initialization.json',scratch_receipt(model,corpus.observer,a.seed))"),
        ("torch.equal(v,observer.state_dict()[k])", "scratch_same_tensor(v,observer.state_dict()[k])"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('Fresh initialization source contract changed: ' + old[:80])
        source = source.replace(old, new)
    filename = str(Path(__file__).resolve()) + ':fresh-main'
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    from experiments.route12 import full_run
    helpers = dict(ScratchModels=FreshModels, scratch_observer=fresh_observer,
                   scratch_receipt=receipt, scratch_save_receipt=save_receipt,
                   scratch_same_tensor=same_state_tensor)
    # Report46 materializes BASE once more using full_run's globals.
    # Export only in this isolated process; no old source file is modified.
    for name, value in helpers.items():
        setattr(full_run, name, value)
    namespace = dict(vars(full_run), **helpers)
    exec(compile(source, filename, 'exec'), namespace)
    entry.BASE = namespace['main']
    old_manifest = entry.manifest
    def manifest():
        value = old_manifest()
        repo = Path(__file__).resolve().parents[2]
        for name in ('train.py', 'initialization.py'):
            p = Path(__file__).resolve().with_name(name)
            value[str(p.relative_to(repo))] = hashlib.sha256(p.read_bytes()).hexdigest()
        return value
    entry.manifest = manifest


def main(argv=None):
    # Formal's parser, dated logs, source guards and resume contracts are retained.
    install()
    return formal.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
