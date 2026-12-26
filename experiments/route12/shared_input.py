"""Keep immutable Native descriptors and all derived sidecar caches run-local."""
import hashlib,shutil,tempfile,os
from pathlib import Path
from .planning_input import Corpus as PlanningCorpus


def local_contexts(corpus,env,contexts):
    result={}
    for q,source in contexts.items():
        source=Path(source);value=hashlib.sha256(source.read_bytes()).hexdigest()
        target=corpus.root/'observation_context'/env.entry['source_sha256']/str(q)/(value+'.npz')
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(dir=target.parent,prefix='.context_');os.close(fd)
            try:
                shutil.copyfile(source,name)
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=value:raise ValueError('Context copy changed')
                os.replace(name,target)
            finally:Path(name).unlink(missing_ok=True)
        elif hashlib.sha256(target.read_bytes()).hexdigest()!=value:
            raise ValueError('Run-local Native descriptor changed')
        result[q]=str(target)
    return result


class Corpus(PlanningCorpus):
    def environment(self,name):
        env=super().environment(name)
        env.observer_context=local_contexts(self,env,env.observer_context)
        return env
