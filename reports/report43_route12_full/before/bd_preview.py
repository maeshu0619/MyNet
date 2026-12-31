"""Content-verified reuse of fixed Codec previews, never learned scores or actions."""
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import scipy
import torch
from .joint_run import AnchorPreview
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256


class ContractPreview(AnchorPreview):
    def __init__(self,root,corpus,reuse=()):
        super().__init__(root)
        repo=Path(__file__).resolve().parents[2]
        dependencies=('experiments/route12/bd_preview.py','experiments/route12/joint_run.py',
            'experiments/route10/preview.py','experiments/route10/rate_worker.py',
            'experiments/route9_joint_prediction/formal.py','experiments/route5_spatial/sr_worker.py',
            'experiments/route9_d1_geometry/measure.py','utils/bdrate/io.py')
        self.contract=dict(schema='route12-preview-immutable-v1',backend=corpus.worker.contract,
            python=sys.version,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
            platform=platform.platform(),sources={name:sha256(repo/name) for name in dependencies})
        path=self.root/'preview_contract.json'
        if path.exists() and json.loads(path.read_text())!=self.contract:
            raise ValueError('Fixed preview contract changed')
        if not path.exists():atomic_json(path,self.contract)
        self.external=[];self.reuse=[];self.hits=0;self.misses=0
        for run in reuse:
            run=Path(run);p=run/'preview_contract.json'
            if p.is_file() and json.loads(p.read_text())==self.contract:self.external.append(run)

    def features(self,state,points,identity):
        from experiments.route9.fast_environment import digest
        from experiments.route9_rd_explore.run import get_grid
        if not hasattr(state,'anchor_id'):state.anchor_id=digest(get_grid(state.anchor))
        tag=state.anchor_id+'_'+identity
        relative=Path('previews')/state.name/str(state.q)/tag
        expected=dict(anchor=state.anchor_id,proposal=identity,source=state.record['entry']['source_sha256'],
                      counts=list(state.sig['counts']),origin=list(state.sig['origin']),q=state.q)
        for run in self.external:
            folder=run/relative;receipt=folder/'verified_preview.json';saved=folder/'features.json'
            if not receipt.is_file() or not saved.is_file():continue
            proof=json.loads(receipt.read_text())
            if proof['input']!=expected or proof['contract']!=self.contract:raise ValueError('Preview input contract mismatch')
            if sha256(saved)!=proof['features_sha256']:raise ValueError('Preview features changed')
            result=json.loads(saved.read_text());order=Path(result['order'])
            if not order.is_file() or sha256(order)!=proof['order_sha256']:raise ValueError('Preview Codec order changed')
            self.hits+=1
            return result
        self.misses+=1
        result=super().features(state,points,identity)
        saved=self.root/relative/'features.json'
        atomic_json(self.root/relative/'verified_preview.json',dict(input=expected,contract=self.contract,
            features_sha256=sha256(saved),order_sha256=sha256(result['order'])))
        return result
