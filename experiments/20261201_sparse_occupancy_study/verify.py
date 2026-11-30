"""Saved-file checks and anchor diagnostics; never imports or runs a codec."""
import argparse
import ast
import csv
import json
from pathlib import Path
import sys

import numpy as np
import openpyxl
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
from distributions import ANCHORS,rows
from structure import observations,nll
from utils.bdrate.io import read_vertices,save_json,sha256
from report import split_packed


def main(folder):
    folder=Path(folder);out=folder/'verification';out.mkdir(exist_ok=False)
    records=json.loads((folder/'complete_records.json').read_text());assert len(records)==36
    assert len(list(folder.glob('*/*/codec/result.json')))==36
    assert len(list(folder.glob('*/*/codec/request.json')))==36
    anchor_rows=[];nll_errors=[];metric_errors=[]
    for r in records:
        x=read_vertices(r['source'])[0];gt=read_vertices(r['GT'])[0];rec=read_vertices(r['codec']['decoded_path'])[0]
        assert len(gt)==8192 and len(rows(x))==len(x) and np.array_equal(x,np.rint(x))
        assert set(ANCHORS)<=set(map(tuple,x)) and np.array_equal(x.min(0),[0,0,0]) and np.array_equal(x.max(0),[127,127,127])
        assert r['bits']==sum(Path(p).stat().st_size*8 for p in r['codec']['streams'])
        assert r['bits']==r['sopa_main_bits']+r['wrapper_bits']+r['slne_bits']
        assert r['wrapper_bits']==584 and r['slne_bits']==0
        assert np.array_equal(rows(np.load(r['codec']['coded_input'])),rows(x//4))
        assert r['codec']['native_counts']==[len(x),len(rows(x//2))]
        assert r['decoded_points']==len(x)
        assert r['operations']['Adjust']==0
        if r['variant']!='baseline':
            a=set(map(tuple,gt));b=set(map(tuple,x))
            assert len(a-b)==r['operations']['Prune'] and len(b-a)==r['operations']['Add']
            assert len(a^b)==64
        vals=observations(r['codec']['sopa_observation'])
        error=abs(sum(nll(*v)for v in vals.values())-r['codec']['sopa_integer_cdf_nll_bits'])
        assert error<1e-6;nll_errors.append(error)
        for tag in ('d1','d2'):
            delta=abs(10*np.log10(3*127**2/r[tag+'_mse'])-r[tag+'_psnr'])
            assert delta<.001;metric_errors.append(delta)
        assert np.isclose(r['decoded_geometry']['d1_equivalent_mse'],r['d1_mse'],rtol=1e-5,atol=1e-4)
        main=Path(r['codec']['streams'][0]).read_bytes();chunks=split_packed(main)
        assert 8*len(main)==r['sopa_main_bits']
        for i,c in enumerate(chunks[:-1]):
            stages=split_packed(c);assert len(stages)==8
            assert 8*len(c)==r['codec']['hierarchy_payload_bits'][i]
        d=cKDTree(rec).query(gt,workers=2)[0]**2
        anchors=np.array([tuple(p) in ANCHORS for p in gt])
        anchor_rows.append(dict(family=r['family'],seed=r['seed'],variant=r['variant'],
            anchor_count=int(anchors.sum()),forward_MSE=float(d.mean()),interior_forward_MSE=float(d[~anchors].mean()),
            anchor_forward_MSE=float(d[anchors].mean()),anchor_fraction_of_forward_SSE=float(d[anchors].sum()/d.sum()),
            anchor_max_distance=float(np.sqrt(d[anchors].max())),
            note='Diagnostic only; anchors remain in every official D1/D2/CD result'))
    protected=json.loads((folder/'protected_before.json').read_text())
    changed=[p for p,h in protected.items() if sha256(p)!=h];assert not changed
    for p in HERE.glob('*.py'):ast.parse(p.read_text())
    with (out/'anchor_diagnostics.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(anchor_rows[0]));w.writeheader();w.writerows(anchor_rows)
    save_json(out/'anchor_diagnostics.json',anchor_rows)
    wb=openpyxl.load_workbook(folder/'final_report/results.xlsx',read_only=True,data_only=True)
    assert wb['Cases'].max_row==37
    assert 'physical_arithmetic_stream_bits' in list(next(wb['SOPA stages'].values))
    wb.close()
    save_json(out/'checks.json',dict(actual_encodes=36,actual_decodes=36,training_steps=0,
        protected_files=len(protected),changed_protected_files=changed,
        all_integer_set_and_charged_operation_checks=True,stream_byte_accounting=True,
        coded_grid_and_saved_counts=True,all_decoded_point_counts_match_saved_N0=True,
        maximum_integer_CDF_sum_error=max(nll_errors),maximum_PSNR_formula_error_dB=max(metric_errors),
        MPEG_D1_vs_independent_KDTree_MSE=True,all_36_Excel_cases=True,physical_arithmetic_stage_bytes=True,
        initial_runner_failures='Two startup/metadata attempts performed zero Actual cases. One interrupted run was continued by reusing every completed result; no completed case was reencoded.',
        limitations='No additional codec repeatability runs, independent test frames, BD-rate, or Network learning tests'))
    save_json(out/'source_sha256.json',{p.name:sha256(p) for p in HERE.glob('*.py')})
    print('PASS 36 Actual cases; protected files unchanged:',len(protected))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_directory',type=Path)
    main(p.parse_args().run_directory)
