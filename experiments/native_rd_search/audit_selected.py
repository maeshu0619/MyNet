"""最終streamに対応する実X0編集数とNative階層を監査する。操作数を推測しない。"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from utils.bdrate.io import read_vertices,save_json,sha256
from utils.bdrate.grid_route import quantize_original
from experiments.native_rd_search.pilot import load,header
from experiments.route6_diagnosis.structure import compare


def main(a):
    rows=[]
    for root in a.roots:
        for case in load(root/'final_completed.json')['cases']:
            gt=read_vertices(case['source'])[0]
            for row in case['mine']:
                v=row['voxel_size'];baseline=quantize_original(gt,v);actual=row['actual']
                parent=Path(actual['streams'][0]).parent.parent
                source=next((parent/n for n in ('MINE_grid.ply','codec_grid.ply','grid.ply')if(parent/n).exists()),None)
                if source is None:raise FileNotFoundError('最終streamの実入力が不明: '+str(parent))
                mine=read_vertices(source)[0]
                if not np.array_equal(mine,np.rint(mine))or len(np.unique(mine,axis=0))!=len(mine):raise ValueError('整数/重複の合法性違反')
                structure=compare(baseline,mine);h=header(actual['streams'][1])
                if h['counts']!=[structure['N0_after'],structure['N1_after']]:raise ValueError('Native保存countsが実X0階層と不一致')
                edit=structure['Add']+structure['Prune']
                rows.append(dict(cloud=Path(case['source']).stem,voxel_size=v,Original_points=len(gt),
                    **structure,net_edit_percent_quantized=100*edit/len(baseline),net_edit_percent_Original=100*edit/len(gt),
                    source_input=str(source),source_input_sha256=sha256(source),main_sha256=sha256(actual['streams'][0]),
                    side_sha256=sha256(actual['streams'][1]),serialized_voxel=h['voxel'],serialized_origin=h['origin'],
                    actual_N0_N1_match=True))
    a.output.mkdir(parents=True,exist_ok=False)
    frame=pd.DataFrame(rows)
    frame.to_csv(a.output/'actual_edits.csv',index=False);frame.to_excel(a.output/'actual_edits.xlsx',index=False)
    save_json(a.output/'verified.json',dict(records=rows,passed=True,
        note='最終集合差分なので、相殺されたAdd/Pruneを二重に計上しない。元NNの0.2%操作率とは別に報告する。'))
    print(frame[['net_edit_percent_quantized','net_edit_percent_Original']].describe().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
