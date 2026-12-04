"""固定したEncoder探索を最後まで実行する。Test結果から設定を変更しない。"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import sha256
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.hybrid import HybridExperiment
from experiments.native_rd_search.curve_choice import finalize


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rule',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='test');p.add_argument('--exposure',type=Path)
    p.add_argument('--frame-index',type=int);p.add_argument('--reuse',nargs='*',default=[]);p.add_argument('--resume',action='store_true')
    p.add_argument('--counts-validation',type=Path);p.add_argument('--coarse-validation',type=Path)
    a=p.parse_args();rule=load(a.rule)
    if a.split=='test'and(a.reuse or a.counts_validation or a.coarse_validation):
        raise ValueError('未知Testには外部Plan/SR候補cacheを持ち込まない。再開は同じoutputの--resumeだけを使う。')
    if a.resume and(a.output/'completed.json').exists():
        if sha256(a.rule)!=load(a.output/'protocol.json')['rule_sha256']:raise ValueError('再開時の固定規則が異なる')
        for file,digest in rule.get('frozen_code_sha256',{}).items():
            if sha256(ROOT/file)!=digest:raise ValueError('再開時のコードが異なる')
    if not(a.resume and(a.output/'completed.json').exists()):
        (HybridExperiment if 'coarse'in rule else Experiment)(a).run()
    if rule.get('curve_rdo')and not(a.output/'final_completed.json').exists():
        finalize(a.output,[a.counts_validation]if a.counts_validation else[],rule['curve_rdo_sweeps'])
