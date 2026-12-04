"""Validation仮説比較表。Native MinkowskiEngineのdiagnosticsと衝突しない名前を使う。"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import pandas as pd
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import save_json

NAMES=['round1','refine','coarse','confirm1','combined0','combined1_v3','rate_seed0','rate_seed1','lower_counts0','lower_counts1']


def main(out):
    out.mkdir(parents=True,exist_ok=False);direct=[];physical=[];selected=[]
    for name in NAMES:
        root=Path('/data/maejima/log/independent_experiments/native_rd_search_20261204_'+name)
        if not root.exists():continue
        for p in root.rglob('row_*.json'):
            r=load(p)
            direct.append(dict(experiment=name,record=str(p),cloud=r.get('cloud'),v=r.get('voxel_size'),
                ratio0=r.get('ratio0'),ratio1=r.get('ratio1'),N0=r.get('n0'),N1=r.get('n1'),
                D1=r.get('d1_psnr'),D2=r.get('d2_psnr'),D1_gain=r.get('D1_gain'),D2_gain=r.get('D2_gain'),
                reference_bits=r.get('bits'),worst_matched_reference=r.get('worst_matched_percent'),
                rate_status='直接SRの診断。ここでのbitsは参照stream値で、新規Actual符号化ではない。'))
        paths=list(root.rglob('actual_row.json'))
        if name=='coarse':paths+=list(root.glob('*/*/*/row.json'))
        if name.startswith('rate_seed'):paths+=list(root.glob('seeds/*/*/row.json'))
        if name=='confirm1':paths+=list(root.rglob('confirmation.json'))
        for p in paths:
            r=load(p);actual=r.get('actual',{})
            if 'streams'not in actual:continue
            bits=8*sum(Path(f).stat().st_size for f in actual['streams'])
            if bits!=r['bits']:raise ValueError('診断実stream bits不一致')
            cloud=r.get('cloud',p.parent.parent.name if 'seeds'in p.parts else p.parts[-4])
            physical.append(dict(experiment=name,record=str(p),cloud=cloud,v=r.get('voxel_size'),
                kind=r.get('kind',r.get('reference_method','SR count realization')),fraction=r.get('fraction'),
                bits=bits,main_bits=actual['sopa_main_bits'],side_bits=actual['wrapper_bits'],
                C=r.get('C'),D1=r.get('d1_psnr'),D2=r.get('d2_psnr'),D1_gain=r.get('D1_gain'),D2_gain=r.get('D2_gain'),
                worst_matched=r.get('worst_matched_percent'),ratio0=r.get('ratio0'),ratio1=r.get('ratio1'),
                direct_equals_Actual=r.get('direct_equals_Actual'),CD=r.get('CD'),
                structure=r.get('structure_from_GT',r.get('structure')),streams=actual['streams']))
        for p in root.rglob('selected.json'):
            r=load(p);selected.append(dict(experiment=name,record=str(p),voxel_size=r['voxel_size'],
                method=r['method'],bits=r['bits'],D1=r['d1_psnr'],D2=r['d2_psnr'],
                worst_matched_percent=r['worst_matched_percent'],role='有限条件診断の選択。全域BD-rate/未知Test結果ではない。'))
    frames={'Direct_SR':pd.DataFrame(direct),'Physical_Actual':pd.DataFrame(physical),'Diagnostic_selection':pd.DataFrame(selected)}
    with pd.ExcelWriter(out/'hypotheses.xlsx',engine='openpyxl')as writer:
        for name,frame in frames.items():
            for column in frame:
                if frame[column].map(lambda v:isinstance(v,(dict,list))).any():
                    import json
                    frame[column]=frame[column].map(lambda v:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else v)
            frame.to_csv(out/(name+'.csv'),index=False);frame.to_excel(writer,sheet_name=name,index=False)
    save_json(out/'scope.json',dict(direct_SR_records=len(direct),physical_actual_records=len(physical),
        role='Validationだけの仮説比較。直接SR/Actualを区別し、有限点をBD-rateと呼ばない。',
        no_new_encoding=True,Test_not_used_for_design=True))
    print({name:len(frame)for name,frame in frames.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
