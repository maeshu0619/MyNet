"""Full-range, split-aware reporting. Invalid curves are retained with reasons."""
import json
import math
from pathlib import Path
import statistics
import subprocess
import os
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator
from scipy.optimize import brentq
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.bdrate.io import read_vertices, save_json, sha256
from utils.bdrate.curves import bd_rate
from experiments.route4_frozen_rd.common import canonical
from experiments.route4_frozen_rd.stages import records
from experiments.route4_frozen_rd.runner import ROOT, VALIDATION


def target_diagnostics(outcome):
    output=[]
    for metric in ('d1','d2'):
        base=sorted(outcome['baseline'],key=lambda r:r[metric+'_psnr'])
        q=np.array([r[metric+'_psnr'] for r in base]);bits=np.array([r['bits'] for r in base])
        if np.any(np.diff(q)<=0) or np.any(np.diff(bits)<=0):
            output.append(dict(method=outcome['method'],gt=outcome['gt'],metric=metric,error='Nonmonotonic/duplicate anchor; no silent envelope'))
            continue
        f=PchipInterpolator(q,np.log10(bits))
        for r in outcome['mine']:
            quality=r[metric+'_psnr']
            row=dict(method=outcome['method'],gt=outcome['gt'],metric=metric,voxel_size=r['voxel_size'],phase=r['phase'],
                bits=r['bits'],quality=quality,interpolation='PCHIP log10(bits)',oracle=bool(r.get('postdecode_info',{}).get('oracle',False)))
            if q[0]<=quality<=q[-1]:
                equal=10**float(f(quality))
                row.update(GT_bits_at_equal_quality=equal,equal_quality_rate_percent=100*(r['bits']/equal-1),
                    additional_rate_change_for_pointwise_minus5_percent=100*(.95*equal/r['bits']-1),
                    correction_budget_bits_for_pointwise_minus5=.95*equal-r['bits'],GT_local_slope=float(f.derivative()(quality)))
            else:row['equal_quality_unavailable']='Outside anchor PSNR range; no extrapolation'
            target=math.log10(r['bits']/.95)
            if math.log10(bits[0])<=target<=math.log10(bits[-1]):
                required=brentq(lambda x:float(f(x))-target,q[0],q[-1])
                row.update(required_quality_for_pointwise_minus5=required,additional_psnr_db=required-quality)
            else:row['required_quality_unavailable']='Target outside measured anchor rate range; no extrapolation'
            row['meaning']='Pointwise -5% sufficient curve condition, not a necessary condition for an average BD-rate of -5%'
            output.append(row)
    return output


def standalone(study,outcomes):
    """Fresh decoder process receives no Original, editing Plan or Network checkpoint."""
    chosen=next((r for r in outcomes if r['method']=='encoder_matched_RD_search'),next(r for r in outcomes if r['method']=='encoder_search'))
    pairs=[r for family in ('baseline','mine') for r in chosen[family] if r['voxel_size']==2.]
    if len(pairs)<2:pairs=[chosen['baseline'][2],chosen['mine'][2]]
    folder=study.folder/'standalone_decoder'
    if folder.exists():
        import time
        folder=study.folder/('standalone_decoder_retry'+str(time.time_ns()))
    folder.mkdir()
    config=json.loads(sorted(study.folder.glob('test_worker*.json'))[-1].read_text())
    config['bootstrap_log']=str(folder/'bootstrap.txt')
    save_json(folder/'config.json',config)
    tasks=[dict(command='decode',folder=str(folder/('case%d'%i)),main=r['codec']['streams'][0],side=r['codec']['streams'][1]) for i,r in enumerate(pairs)]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with (folder/'stdout.txt').open('x') as out,(folder/'stderr.txt').open('x') as err:
        proc=subprocess.run([study.args.sparse_python,'-B',str(Path(__file__).with_name('codec_worker.py')),str(folder/'config.json')],
            input=''.join(json.dumps(t)+'\n' for t in tasks+[dict(command='stop')]),text=True,stdout=out,stderr=err,cwd=ROOT,env=env,timeout=300)
    if proc.returncode:raise RuntimeError('Standalone decoder failed')
    messages=[json.loads(l) for l in (folder/'stdout.txt').read_text().splitlines() if l.startswith('{"ready":') or l.startswith('{"ok":')]
    checks=[]
    for parent,message in zip(pairs,messages[1:]):
        if not message['ok']:raise RuntimeError(message)
        a=read_vertices(parent['codec']['decoded_path'])[0];b=read_vertices(message['result']['decoded_path'])[0]
        checks.append(dict(parent=parent['file'],decoded_set_identical=bool(np.array_equal(canonical(a),canonical(b))),
            decoder_inputs='Native weights + main + side only; no Original GT, Network checkpoint, candidate index or Plan'))
    save_json(folder/'checks.json',checks)
    return checks


def generate(study):
    if study.stage=='report_with_oracle' and (study.folder/'fixed_prune_validation_completed.json').exists():
        status=json.loads((study.folder/'fixed_prune_validation_completed.json').read_text())
        if status.get('adopt_for_Test'):
            import time
            while not (study.folder/'fixed_prune_test_completed.json').exists():time.sleep(5)
    output=study.folder/'report'
    if output.exists():
        import time
        output=study.folder/('report_retry'+str(time.time_ns()))
    output.mkdir()
    outcomes=json.loads((study.folder/'test_outcomes.json').read_text())
    supplement=study.folder/'rd_pool_oracle/outcomes.json'
    if supplement.exists():outcomes+=json.loads(supplement.read_text())
    fixed=study.folder/'fixed_prune_control/outcomes.json'
    if fixed.exists():outcomes+=json.loads(fixed.read_text())
    selection=json.loads((study.folder/'selection.json').read_text())
    metadata={r['file']:r for r in records(study,'test')}
    summaries=[];targets=[];pointrows=[]
    for x in outcomes:
        targets+=target_diagnostics(x)
        for reference in ('fair','conventional'):
            if reference not in x:continue
            for metric in ('d1','d2'):
                for interp in ('akima','pchip'):
                    r=x[reference][metric][interp]
                    summaries.append(dict(r,gt=x['gt'],method=x['method'],reference=reference,metric=metric,interpolation=interp,
                        role='UNTRANSMITTED ORACLE DIAGNOSTIC' if 'oracle' in x['method'] else 'implemented codec'))
        for series in ('baseline','mine'):
            for index,r in enumerate(x[series]):
                r=dict(metadata.get(r['file'],{}),**r)
                pointrows.append(dict(method=x['method'],series=series,rate_index=index,**r))
    averages=[]
    for method in sorted({r['method'] for r in summaries}):
        for reference in ('fair','conventional'):
            for metric in ('d1','d2'):
                for interp in ('akima','pchip'):
                    rows=[r for r in summaries if (r['method'],r['reference'],r['metric'],r['interpolation'])==(method,reference,metric,interp)]
                    if not rows:continue
                    values=[r['bd_rate_percent'] for r in rows if r['status']=='ok']
                    averages.append(dict(method=method,reference=reference,metric=metric,interpolation=interp,
                        bd_rate_percent=statistics.mean(values) if len(values)==4 else None,
                        valid_curves=len(values),expected_curves=4,role=rows[0]['role']))
    sampling=[]
    for gt in sorted({x['gt'] for x in outcomes}):
        original=next(x for x in outcomes if x['gt']==gt and x['method']=='route4')
        dense=next(x for x in outcomes if x['gt']==gt and x['method']=='A_steps')
        for metric in ('d1','d2'):
            a=original['fair'][metric]['akima'];b=dense['fair'][metric]['akima']
            if a['status']!='ok' or b['status']!='ok':continue
            interval=(max(a['psnr_low'],b['psnr_low']),min(a['psnr_high'],b['psnr_high']))
            results=[]
            for case in (original,dense):
                base=case['baseline'];mine=case['mine']
                results.append(bd_rate([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],
                    [r['bpp'] for r in mine],[r[metric+'_psnr'] for r in mine],interval=interval))
            sampling.append(dict(gt=gt,metric=metric,common_interval=interval,six=results[0],nine=results[1],
                interpretation='Same Route4 mapping; knot-density sensitivity, NOT a new Network/codec gain'))
    shared=[]
    for x in outcomes:
        reference=next(r for r in outcomes if r['gt']==x['gt'] and r['method']=='route4')
        for metric in ('d1','d2'):
            a=reference['fair'][metric]['akima'];b=x['fair'][metric]['akima']
            if a['status']!='ok' or b['status']!='ok':continue
            interval=(max(a['psnr_low'],b['psnr_low']),min(a['psnr_high'],b['psnr_high']))
            if interval[1]<=interval[0]:continue
            values=[]
            for case in (reference,x):
                base,mine=case['baseline'],case['mine']
                values.append(bd_rate([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],
                    [r['bpp'] for r in mine],[r[metric+'_psnr'] for r in mine],interval=interval))
            shared.append(dict(gt=x['gt'],method=x['method'],metric=metric,interval=interval,
                Route4_on_same_interval=values[0],method_on_same_interval=values[1],
                meaning='Auxiliary pairwise intersection; full-range primary results are retained'))
    save_json(output/'summary.json',dict(averages=averages,curves=summaries,target_diagnostics=targets,sampling=sampling,shared_intervals=shared,selection=selection))
    save_json(output/'all_RD_points.json',pointrows)
    # Current task leaves existing Routes and checkpoints byte-for-byte unchanged.
    before=json.loads((study.folder/'protected_before.json').read_text());after={p:sha256(p) for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    save_json(output/'protected_after.json',after);save_json(output/'source_integrity.json',dict(files=len(before),changed=changed))
    decoder=standalone(study,outcomes)
    w=openpyxl.Workbook();w.remove(w.active)
    def sheet(name,rows):
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));s.append(keys)
        for r in rows:
            values=[]
            for k in keys:
                value=json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list,tuple)) else r.get(k)
                if isinstance(value,str) and len(value)>32000:
                    value='Large metadata: see full JSON record '+str(r.get('file','stage journal'))
                values.append(value)
            s.append(values)
        s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
        for col in s.columns:s.column_dimensions[col[0].column_letter].width=min(45,max(14,len(str(col[0].value))+2))
    pilot=records(study,'pilot');select=records(study,'select');test=records(study,'test')
    basemap={(r['gt'],r['voxel_size'],tuple(r['phase'])):r for r in pilot+select+test if r.get('baseline') and not r.get('postdecode')}
    quantization_counts={}
    def enrich(r):
        r=dict(r);b=basemap.get((r['gt'],r['voxel_size'],tuple(r['phase'])))
        quant_key=(r['gt'],r['voxel_size'],tuple(r['phase']))
        if quant_key not in quantization_counts:
            from experiments.route4_frozen_rd.common import grid
            q,_=grid(study.xyz(r['gt']),r['voxel_size'],r['phase'])
            quantization_counts[quant_key]=len(q)
        r['quantized_GT_voxels']=quantization_counts[quant_key]
        r['quantization_point_reduction_percent']=100*(1-r['quantized_GT_voxels']/r['original_points'])
        import struct
        side=Path(r['codec']['streams'][1]).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
        head=struct.unpack(fmt,side[:size])
        if head[-2]>0:
            r['encoded_input_voxels']=int(np.frombuffer(side[size:size+8],dtype='<u8')[0])
            r['net_Network_voxel_change']=r['encoded_input_voxels']-r['quantized_GT_voxels']
        if b is not None:
            input_delta=r.get('edit_geometry',{}).get('d1',0)-b.get('edit_geometry',{}).get('d1',0)
            decoded_delta=r['d1_mse']-b['d1_mse']
            r.update(same_setting_baseline_bits=b['bits'],same_setting_Actual_percent=100*(r['bits']/b['bits']-1),
                input_edit_D1_MSE_delta=input_delta,decoded_D1_MSE_delta=decoded_delta,
                decoded_D2_MSE_delta=r['d2_mse']-b['d2_mse'],
                decoded_to_input_MSE_change_ratio=decoded_delta/input_delta if abs(input_delta)>1e-12 else None)
        r.update({op+'_count':r.get('operation_audit',{}).get('counts',{}).get(op) for op in ('Add','Prune','Adjust')})
        r.update(edit_chamfer=r.get('edit_geometry',{}).get('chamfer'),edit_D1_MSE=r.get('edit_geometry',{}).get('d1'))
        for k in ('sopa_main_bits','slne_side_bits','wrapper_bits','additional_origin_bits','encode_seconds','decode_seconds','encode_count','decode_count'):
            r[k]=r['codec'].get(k)
        return r
    pointrows=list(map(enrich,pointrows));pilot=list(map(enrich,pilot));select=list(map(enrich,select));test=list(map(enrich,test))
    sheet('Dataset BD-rate',averages);sheet('Per cloud BD-rate',summaries);sheet('All measured RD points',pointrows)
    sheet('Pointwise target minus5',targets);sheet('Six vs nine points',sampling)
    sheet('Shared interval vs Route4',shared)
    sheet('Validation pilot',pilot);sheet('Validation full curves',select);sheet('Test candidates',test)
    individual=[]
    for r in pilot:
        if r['label']!='oracle_leave_one':continue
        full=next(x for x in pilot if x['gt']==r['gt'] and x['label']=='C_strength' and x['strength']==1.)
        before=study.geometry(r['gt'],read_vertices(full['codec']['decoded_path'])[0])
        after=study.geometry(r['gt'],read_vertices(r['codec']['decoded_path'])[0])
        individual.append(dict(gt=r['gt'],omitted_candidate=r['omit'],bits=r['bits'],full_bits=full['bits'],
            bit_change=r['bits']-full['bits'],D1_psnr_change=r['d1_psnr']-full['d1_psnr'],
            D2_psnr_change=r['d2_psnr']-full['d2_psnr'],exact_decoded_D1_MSE_change=after['d1']-before['d1'],
            exact_decoded_Chamfer_change=after['chamfer']-before['chamfer'],
            scope='Priority first/middle/last per family; NOT every edit or exhaustive subset search'))
    sheet('Finite leave one edit out',individual)
    ties=study.folder/'validation_quantization_ties.json'
    if ties.exists():sheet('Quantization tie diagnostic',json.loads(ties.read_text()))
    sheet('Standalone decoder',decoder)
    times=[]
    for p in study.folder.glob('*timings*.json'):times.append(dict(file=p.name,**json.loads(p.read_text())))
    sheet('Measured run costs',times)
    w.save(output/'results.xlsx')
    methods=['route4','A_steps','B_grid','C_strength','combined','encoder_search','encoder_search_translation','untransmitted_projection_oracle']
    if supplement.exists():methods.insert(-1,'encoder_matched_RD_search')
    if fixed.exists():methods.insert(4,'fixed_prune_only')
    colors=plt.cm.tab10(np.linspace(0,1,len(methods)))
    for metric in ('d1','d2'):
        fig,axes=plt.subplots(2,2,figsize=(14,11))
        for ax,gt in zip(axes.flat,sorted({x['gt'] for x in outcomes})):
            anchor=next(x for x in outcomes if x['gt']==gt and x['method']=='route4')['baseline']
            ax.plot([r['bpp'] for r in anchor],[r[metric+'_psnr'] for r in anchor],'ko-',label='zero-origin Baseline',lw=2)
            for method,color in zip(methods,colors):
                row=next(x for x in outcomes if x['gt']==gt and x['method']==method);mine=row['mine']
                ax.plot([r['bpp'] for r in mine],[r[metric+'_psnr'] for r in mine],marker='.',color=color,
                    linestyle='--' if 'oracle' in method else '-',label=method,alpha=.85)
                if method in ('B_grid','encoder_search'):
                    base=row['baseline'];ax.plot([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],color=color,linestyle=':',alpha=.7,label=method+' fair anchor')
            ax.set(xscale='log',xlabel='Actual bits / Original GT points',ylabel=metric.upper()+' PSNR [dB]',title=Path(gt).stem)
            ax.grid(alpha=.25);ax.legend(fontsize=6)
        fig.suptitle('Frozen-checkpoint held-out frames; dashed oracle requires UNTRANSMITTED corrections')
        fig.tight_layout();fig.savefig(output/(metric+'_RD.png'),dpi=170);fig.savefig(output/(metric+'_RD.pdf'));plt.close(fig)
    # Explicitly distinguish observed finite alternatives from a global upper bound.
    text=['2026-11-29 既存Route4 checkpointによる独立RD改善実験',
        '新規訓練なし。Route1-4、通常訓練、Native Codec、既存checkpoint/logは変更しない。',
        'Validation: '+str(study.protocol['validation']),'Test（設定固定後のみ）: '+str(study.protocol['test']),
        '法線: Original GT Open3D KNN16 float32 + GT近傍16グラフの最小全域森で符号のみ整合。公式CTC法線ではなく、先行論文と直接同条件の比較は未確認。',
        '初期pilotの未整合法線値は既存ログに保持。Validation選定前に保存復号を同一座標のまま再計測し、D1不変を照合。Testの結果を見た法線調整は行わない。',
        '主結果: 全品質範囲の共通PSNR区間、実総bits、Original点数分母。外挿・事後の点除去なし。',
        'A_stepsは同じRoute4の9点測定。6点とのBD差は補間感度であり、新しい圧縮器の性能向上とは扱わない。',
        'B_grid/combinedはValidationで原点・強度等を固定。fair Baselineの原点も同じ8候補からBaseline自身のValidation RDで独立選定。conventionalは従来原点0。',
        'Encoder searchはBaselineにも同じ事前定義した原点/量子化集合を許す。MINEは編集なしも含める。',
        'Encoder targetは原点0 BaselineのD1/D2から各0.25dB下げた明示品質制約。これを同品質とは扱わず、実際のPSNRでBDを計算。',
        '原点は既存MYSP0001の3 float64フィールド192bitsで送信。全wrapper584bitsを両系列に課金し、追加フィールドは0bits。',
        'roundはnp.rintのhalf-to-even。整数GTのv=1で半voxel原点を選ぶとtieが多発し、unique後の点数も変わる。量子化による点数減少とNetworkのPruneを別列で記録。',
        'Checkpoint/strength/候補番号はgeometry復号の入力ではないため伝送不要。選択したstream自体に倍率・原点・stage countsがある。',
        'serialized_translationはOriginalを使ってEncoder側で単一global translationを計算し、L2<=v/4に制限して既存原点フィールドで送る。Baselineにも同じ処理。',
        'untransmitted_projection_oracleは各復号点をGT最近傍へL2<=v/4だけ動かす診断。補正情報未送信であり、実装可能BD性能に含めない。',
        '同一Planのprefix/操作種類/9件以下のpriority層別leave-one-outは有限診断。全編集の全件除去、全2^K部分集合、大域最適の証明は行っていない。',
        '数値、各条件C、幾何、D1/D2、追加bits、時間、目標-5%までの追加削減/必要PSNRはresults.xlsx/summary.jsonに保存。',
        '', 'Dataset BD-rate [%]:']
    for r in averages:
        if r['interpolation']=='akima':text.append(str(r))
    text+=['','Validationで固定した設定:',json.dumps(selection['methods'],ensure_ascii=False,indent=2),
        'Encoder search候補:',json.dumps(selection['encoder_search'],ensure_ascii=False,indent=2),
        'Actual符号化回数はfresh actual_encodesを参照。各通常測定は主encode1回+検証decode2回。NetworkのNative GT観測encodeは別であり、この回数に含めない。',
        '既存codec cache再利用の時間0はcold実行時間ではない。Native fresh時間と実験wall timeを分離して記録。',
        'pilotのmetric_secondsは編集幾何評価も含むwall time。encode/decodeは独立した同期timer。',
        'Source integrity: '+str(dict(files=len(before),changed=changed)),
        'Fresh standalone decoder checks: '+str(decoder),
        'Pointwise -5%条件は全品質点で満たせば十分だが、平均BD -5%の必要条件ではない。範囲外の目標品質は外挿しない。',
        '長期訓練性能・未知系列汎化・公式CTC D2による論文優位性は主張しない。']
    with (output/'report.txt').open('x') as f:f.write('\n'.join(text)+'\n')
    print(json.dumps(averages,indent=2),flush=True)
    return output
