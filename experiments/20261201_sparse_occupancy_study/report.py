"""Saved-data analysis: Actual bytes, CDF NLL, matched controls and RD."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import openpyxl
from scipy.stats import spearmanr,pearsonr
from structure import decompose
from distributions import rows

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,read_vertices,sha256,json_safe


def summarize(folder):
    folder=Path(folder);out=folder/'report';out.mkdir(exist_ok=False)
    records=[json.loads(s) for s in (folder/'records.jsonl').read_text().splitlines()]
    baseline={(r['family'],r['seed']):r for r in records if r['variant']=='baseline'}
    table=[];levels=[];payload=[];stages=[];deltas=[]
    for r in records:
        b=baseline[r['family'],r['seed']];h=r['hierarchy'];bh=b['hierarchy']
        row=dict(family=r['family'],seed=r['seed'],variant=r['variant'],input_points=r['input_points'],
            GT_points=r['GT_points'],decoded_points=r['decoded_points'],N1=h[1]['occupied'],N2=h[2]['occupied'],N3=h[3]['occupied'],
            total_bits=r['bits'],main_bits=r['sopa_main_bits'],wrapper_bits=r['wrapper_bits'],SLNE_bits=r['slne_bits'],bpp=r['bpp'],
            actual_C_percent=100*(r['bits']/b['bits']-1),delta_bits=r['bits']-b['bits'],
            D1_PSNR=r['d1_psnr'],D2_PSNR=r['d2_psnr'],D1_MSE=r['d1_mse'],D2_MSE=r['d2_mse'],
            delta_D1_dB=r['d1_psnr']-b['d1_psnr'],delta_D2_dB=r['d2_psnr']-b['d2_psnr'],
            input_CD=r['input_geometry']['chamfer_squared_sum'],decoded_CD=r['decoded_geometry']['chamfer_squared_sum'],
            decoded_max_distance=r['decoded_geometry']['max_point_distance'],input_max_distance=r['input_geometry']['max_point_distance'],
            Add=r['operations']['Add'],Prune=r['operations']['Prune'],Adjust=r['operations']['Adjust'],
            operations=r['operations']['charged_operations'],native_CDF_NLL=r['codec']['sopa_integer_cdf_nll_bits'],
            N2_isolated6=h[2]['isolated6'],N2_single_child_ratio=h[2]['single_child_parent_ratio'],
            N2_mask_entropy=h[2]['mask_entropy_per_parent'],N2_mean_degree6=h[2]['mean_degree6'],
            N2_connected_components6=h[2]['connected_components6'],N2_largest_component_fraction=h[2]['largest_component_fraction6'],
            hierarchy_counts=[v['occupied'] for v in h],native_counts=r['codec']['native_counts'],
            chain_statistics=r['chain_statistics'],native_seconds=r['codec']['codec_and_observer_seconds'],measurement=r['file'])
        if r['variant']!='baseline':
            before=np.load(b['codec']['coded_input']);after=np.load(r['codec']['coded_input'])
            rcoords=rows(read_vertices(r['codec']['decoded_path'])[0]);bcoords=rows(read_vertices(b['codec']['decoded_path'])[0])
            row.update(coded_occupancy_equal=np.array_equal(rows(before),rows(after)),
                native_counts_equal=r['codec']['native_counts']==b['codec']['native_counts'],
                decoded_coordinate_set_equal=np.array_equal(rcoords,bcoords),
                same_GT_quality_nonworse=bool(r['d1_mse']<=b['d1_mse'] and r['d2_mse']<=b['d2_mse']),
                rate_and_quality_success=bool(r['bits']<b['bits'] and r['d1_mse']<=b['d1_mse'] and r['d2_mse']<=b['d2_mse']))
            d=decompose(b['codec']['sopa_observation'],r['codec']['sopa_observation'])
            d.update(family=r['family'],seed=r['seed'],variant=r['variant'],actual_main_bit_delta=r['sopa_main_bits']-b['sopa_main_bits'],
                payload_delta=sum(r['codec']['hierarchy_payload_bits'])-sum(b['codec']['hierarchy_payload_bits']),
                seed_coords_delta=r['codec']['coded_seed_coords_bits']-b['codec']['coded_seed_coords_bits'],
                pack_header_delta=r['codec']['main_pack_header_bits']-b['codec']['main_pack_header_bits'])
            assert d['actual_main_bit_delta']==d['payload_delta']+d['seed_coords_delta']+d['pack_header_delta']
            deltas.append(d)
        table.append(row)
        for level in h:levels.append(dict(family=r['family'],seed=r['seed'],variant=r['variant'],**level))
        for s in r['codec']['sopa_stages']:stages.append(dict(family=r['family'],seed=r['seed'],variant=r['variant'],**s))
        for i,bits in enumerate(r['codec']['hierarchy_payload_bits']):
            payload.append(dict(family=r['family'],seed=r['seed'],variant=r['variant'],coded_level=i+2,
                basic_encode_level=i,payload_bits=bits,integer_CDF_NLL=sum(s['integer_cdf_nll_bits'] for s in r['codec']['sopa_stages'] if s['level']==i)))
    # Cross-family comparisons below are structural coding difficulty only.
    # Matched controls verify hierarchical-count and coded-state confounds.
    controls=[]
    for seed in sorted({r['seed'] for r in records}):
        b=baseline.get(('random_sparse',seed))
        if b is None:continue
        for family in ('leaf_phase_control','coarse_sibling_control'):
            r=baseline.get((family,seed))
            if r is None:continue
            controls.append(dict(seed=seed,family=family,
                all_level_counts_equal=[v['occupied'] for v in b['hierarchy']]==[v['occupied'] for v in r['hierarchy']],
                coded_coordinates_equal=np.array_equal(rows(np.load(b['codec']['coded_input'])),rows(np.load(r['codec']['coded_input']))),
                native_counts_equal=b['codec']['native_counts']==r['codec']['native_counts'],
                random_bits=b['bits'],control_bits=r['bits'],delta_bits=r['bits']-b['bits'],
                random_NLL=b['codec']['sopa_integer_cdf_nll_bits'],control_NLL=r['codec']['sopa_integer_cdf_nll_bits'],
                decoded_coordinate_set_equal=np.array_equal(rows(read_vertices(b['codec']['decoded_path'])[0]),rows(read_vertices(r['codec']['decoded_path'])[0])),
                use='Same-count structural difficulty control, NOT RD between different GTs'))
    correlation=[];base_table=[r for r in table if r['variant']=='baseline']
    for feature in ('input_points','N1','N2','N3','N2_isolated6','N2_single_child_ratio','N2_mask_entropy','N2_mean_degree6',
                    'N2_connected_components6','N2_largest_component_fraction','native_CDF_NLL'):
        x=np.array([r[feature] for r in base_table]);y=np.array([r['main_bits'] for r in base_table])
        if np.ptp(x)==0:correlation.append(dict(feature=feature,status='constant; correlation undefined',n=len(x)));continue
        correlation.append(dict(feature=feature,status='exploratory; confounded, not causal',n=len(x),
            spearman=float(spearmanr(x,y).statistic if hasattr(spearmanr(x,y),'statistic') else spearmanr(x,y)[0]),
            pearson=float(pearsonr(x,y)[0])))
    for name,data in [('case_results',table),('hierarchy',levels),('actual_level_payload',payload),('SOPA_stages',stages),
                      ('NLL_decomposition',deltas),('matched_controls',controls),('baseline_correlations',correlation)]:
        save_json(out/(name+'.json'),data)
        keys=list(dict.fromkeys(k for r in data for k in r))
        with (out/(name+'.csv')).open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            for r in data:w.writerow({k:json.dumps(json_safe(v),ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    w=openpyxl.Workbook();w.remove(w.active)
    for name,data in [('Cases',table),('Hierarchy',levels),('Actual level bits',payload),('SOPA stages',stages),
                      ('NLL decomposition',deltas),('Matched controls',controls),('Correlations',correlation)]:
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in data for k in r));s.append(keys)
        for r in data:
            vals=[]
            for k in keys:
                v=r.get(k)
                if isinstance(v,(list,dict)):v=json.dumps(json_safe(v),ensure_ascii=False)
                if isinstance(v,float) and not math.isfinite(v):v=str(v)
                vals.append(v)
            s.append(vals)
        s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
    w.save(out/'results.xlsx')
    edits=[r for r in table if r['variant']!='baseline'];wins=[r for r in edits if r['rate_and_quality_success']]
    lines=['人工Sparse Tensor占有構造のActual実験（2026-12-01）','',
        '新規訓練・Network編集なし。AE0/SR2、Voxel1.0、GT8192点、座標0～127、共通8bboxアンカー。',
        '各GTのAdd/Prune編集は64回（pairedは32Prune+32Add）。Adjustと全体座標変換は使わない。',
        '6分布×2seed×3case=36回。各caseは新規encode1/decode1。未実行の値は実測値として記録しない。',
        '構造の単純さ・node数・密度だけで有利と仮定せず、実stream bytesで判定。',
        '表のbaseline同士は符号化難易度の比較のみ。品質改善は同じGT内だけで判定。',
        'D1/D2はOriginal synthetic GT対Actual復号点群のMPEG pc_error、resolution127、dropdups2。',
        '共通GT法線はKNN16 PCA推定。ランダム/孤立分布には真の表面法線がなく、D2はこの推定場に依存する診断値。',
        '固定条件のみのためBD-rateは算出しない。8iでの性能や先行研究超えを主張しない。','',
        '1. 未編集人工分布の符号化難易度',
        'family seed | N0/N1/N2/N3 | total/main/overhead bits | SOPA integer-CDF NLL']
    for r in base_table:lines.append(f"{r['family']} {r['seed']} | {r['input_points']}/{r['N1']}/{r['N2']}/{r['N3']} | "
        f"{r['total_bits']}/{r['main_bits']}/{r['wrapper_bits']} | {r['native_CDF_NLL']:.6f}")
    lines+=['','2. 全階層の占有数を一致させた対照']
    for r in controls:lines.append(json.dumps(r,ensure_ascii=False))
    lines+=['','3. 同一GTからの全編集比較（負Cが改善、PSNR差は正が改善）',
            'family seed variant | Add/Prune | Δbits | C[%] | ΔD1[dB] | ΔD2[dB] | N2 | 両品質維持してbits減']
    for r in edits:lines.append(f"{r['family']} {r['seed']} {r['variant']} | {r['Add']}/{r['Prune']} | {r['delta_bits']} | "
        f"{r['actual_C_percent']:+.6f} | {r['delta_D1_dB']:+.6f} | {r['delta_D2_dB']:+.6f} | {r['N2']} | {r['rate_and_quality_success']}")
    lines+=['','4. 大きくbitsが変わった事例（事前定義: |C|>=1%または|Δbits|>=128）']
    for r in sorted(edits,key=lambda r:abs(r['delta_bits']),reverse=True):
        if abs(r['actual_C_percent'])<1 and abs(r['delta_bits'])<128:continue
        d=next(d for d in deltas if (d['family'],d['seed'],d['variant'])==(r['family'],r['seed'],r['variant']))
        lines.append(json.dumps(dict(family=r['family'],seed=r['seed'],variant=r['variant'],delta_bits=r['delta_bits'],
            C_percent=r['actual_C_percent'],counts=r['native_counts'],D1_delta=r['delta_D1_dB'],D2_delta=r['delta_D2_dB'],NLL=d),ensure_ascii=False))
    lines+=['','5. 品質と符号量の両立',f'両MPEG MSE非悪化かつ総bits減少: {len(wins)}/{len(edits)}編集case。',
        '「単にPSNRが1dB以内」は品質一致にしない。PSNRとMSEはnative tool出力精度の値を追加丸めせず計算。',
        'Actual main bits = hierarchy arithmetic payload + coarsest raw-coordinate payload + uint32 pack header。',
        '総bitsはさらに共通584bit wrapperを含む。AE0なのでSLNEは0。NLLと物理bytesは同一指標ではない。',
        '固定CDF label差＋編集後context差＋出現/消滅symbol NLL差=Actual整数CDF NLL差を全編集で照合。',
        '未編集labelのCDF変化はcontext変化として別集計した。新symbolにはGT側確率を外挿しない。','',
        '6. Route1の設計への含意（人工分布の限定結論）',
        '入力N0や葉のmask entropyだけで符号量を予測しない。符号化される1/4格子と、その上の祖先構造を優先する。',
        '保存点数N0/N1は固定長side streamだがSRのtop-k復元点数を変える。rate特徴と復号品質特徴に分けて使う。',
        '単点Pruneのほか、1/4セルを完全に空にする小さなPrune bundle、粗いmaskを変えるAdd/Prune pairを候補にする。',
        '粗い構造を変えない操作は符号量候補として無駄になる場合があるが、SR点数・品質を調整する役割は別に検証する。',
        '最小Network: 既存幾何Encoder + 各階層のcounts/mask/6近傍 + frozen SOPA入力 + 編集後構造差分 → 小型Where/Amount + Plan RD回帰器。',
        '最初から全体AttentionやCodecの作り直しは必要としない。予測器はActual総bitsと復号D1/D2を教師にする。',
        '上記は追加設計案であり、学習済みNetworkの改善を実証したものではない。','',
        '7. 再現',
        'myNet、myOA環境: PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B experiments/20261201_sparse_occupancy_study/run.py --output NEW_DIRECTORY',
        '条件限定例: 同コマンドに --families plane sphere --seeds 0 を追加。最大6分布/2seed、36Actualを超えない。',
        '生成/合法性検査のみ: python -B experiments/20261201_sparse_occupancy_study/run.py --self-check',
        '保存値の再集計のみ: python -B experiments/20261201_sparse_occupancy_study/run.py --analyze RUN_DIRECTORY （report未作成の場合）',
        '根拠: distributions.py generate/edit、worker.py encode wrapper、structure.py hierarchy/decompose。',
        'Native根拠: SparsePCGC/test/coder.py BasicCoder.encode:46/pack_bitstream:99、LossyCoderDense.downscale:354/upscale:373、models/decoder.py upsample:87。',
        'すべて新しい独立ディレクトリ内の成果物。Route1～4、Codecソース、checkpoint、既存ログは変更しない。']
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    save_json(out/'summary.json',dict(cases=len(records),edited_cases=len(edits),rate_and_quality_wins=len(wins),
        actual_encodes=len(records),actual_decodes=len(records),new_training_steps=0,BD_rate_measured=False,
        maximum_NLL_closure_error=max((d['closure_error'] for d in deltas),default=0),
        matched_controls=controls))
    save_json(out/'manifest.json',{p.name:sha256(p) for p in out.iterdir() if p.is_file()})
    print('REPORT',out,flush=True)
