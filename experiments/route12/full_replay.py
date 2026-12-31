"""Measured hybrid-cache-only diagnostic: no GPU inference or invented responses."""
import json,hashlib
from pathlib import Path

class ReplayMiss(RuntimeError):pass
class MeasuredReplay:
    def __init__(self,root):
        # Read the protected signature, never impersonate an arbitrary backend.
        from utils.bdrate.io import sha256
        protected=Path(root).parent/'protected'
        saved=json.loads((protected/'native_contract.json').read_text())
        signature=saved['signature']
        calculated=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        if calculated!=saved['contract'] or signature['backend']!='hybrid':raise ValueError('Invalid protected hybrid signature')
        repo=Path(__file__).resolve().parents[2]
        for relative,digest in signature['source_sha256'].items():
            if sha256(repo/relative)!=digest:raise ValueError('Measured replay Native source mismatch: '+relative)
        for name,digest in signature['weights'].items():
            if sha256(protected/('native_'+name+'.pth'))!=digest:raise ValueError('Measured replay Codec weight mismatch: '+name)
        self.contract=calculated
        self.profile_seconds=0.;self.profile_requests=0
    def request(self,*args,**kwargs):
        raise ReplayMiss('Hybrid cache-only: unmeasured request; no value was substituted. '+str(args[:1])[:160])
    def close(self):pass

def replay_factory(root):return MeasuredReplay(root)

from .bd_preview import ContractPreview
class CacheOnlyPreview(ContractPreview):
    def start(self,*args,**kwargs):
        raise ReplayMiss('Unmeasured hybrid preview: GPU launch is forbidden in cache-only mode')
