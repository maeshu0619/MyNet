"""Report saved frozen-Plan replacement measurements without running a codec."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from scipy.integrate import quad
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.route4_local_replacement import PREVIOUS
from experiments.route4_group_rd import scores
from experiments.route4_frozen_rd.runner import rowhash
from experiments.route4_frozen_rd.common import canonical
from utils.bdrate.io import save_json,sha256,json_safe,read_vertices


def load(p):return json.loads(p.read_text())


def native_state_audit(root):
    """Read integer codec inputs and serialized counts, without new encoding."""
    out=root/'final_report';comparisons=load(out/'candidate_comparisons.json')
    previous=load(PREVIOUS/'validation9.json');cache={};records=[]
    def state(file,codec):
        if file in cache:return cache[file]
        source=Path(file).parent/'input_grid.ply'
        if not source.exists():return None
        q,_=read_vertices(source)
        assert np.array_equal(q,np.rint(q))
        raw=Path(codec['streams'][-1]).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
        magic,ae,sr,v,rx,ry,rz,n,nbytes=struct.unpack(fmt,raw[:size])
        assert magic==b'MYSP0001' and ae==0 and sr==2 and n==2 and nbytes==0
        counts=np.frombuffer(raw[size:size+8*n],dtype='<u8').tolist()
        local=q-np.array([rx,ry,rz]);p1=canonical(local//2);p2=canonical(p1//2)
        assert counts==[len(q),len(p1)],(counts,len(q),len(p1))
        r=dict(input_points=len(q),half_resolution_points=len(p1),coded_quarter_resolution_points=len(p2),
               serialized_counts=counts,reference=[rx,ry,rz],coarse_coordinate_hash=rowhash(p2),
               decoded_points=codec['decoded_points'])
        cache[file]=r;return r
    for c in comparisons:
        old=next(r for curve in previous['curves'] if curve['gt']==c['gt'] for r in curve['mine'] if r['voxel_size']==c['voxel'])
        measured=load(Path(c['measurement']));new=state(c['measurement'],measured['codec']);base=state(old['file'],old['codec'])
        if new is None or base is None:
            records.append(dict(cloud=c['cloud'],voxel=c['voxel'],profiles=c['profiles'],status='Input cache unavailable'));continue
        records.append(dict(cloud=c['cloud'],voxel=c['voxel'],profiles=c['profiles'],status='verified',starting=base,new=new,
            coarse_occupancy_equal=new['coarse_coordinate_hash']==base['coarse_coordinate_hash'],
            counts_equal=new['serialized_counts']==base['serialized_counts'],decoded_equal=c['decoded_coordinate_set_equal_start'],
            input_grid_changed=c['input_grid_changed'],delta_bits=c['delta_bits_vs_start'],delta_D1=c['delta_D1'],delta_D2=c['delta_D2']))
    save_json(out/'native_state_analysis.json',records)
    lines=['Native状態の読み取り再解析（新規Actual0回）','',
        '実コード: compress/octree/SparsePCGC/models/model.py PCCModel.__init__:23、test/coder.py LossyCoderDense.downscale:354、upscale:373。',
        'SRのdownsamplerはkernel2/stride2のMaxPoolingを2回行う。毎段の入力点数を保存している。',
        'models/decoder.py UpSampler1Stage.upsample:87では、保存点数num_pointsでistopkを行う。',
        'AE0/SR2の復号入力は主streamの低解像度構造と、2段の保存点数。元の全微細Voxel配置をそのまま送信・復元するわけではない。',
        '各Actualのside streamを読み、保存点数が入力Nおよび1/2解像度のunique点数と一致することを検査。',
        '以下の1/4構造数は実codec入力・floor poolingからの再計算。Nativeの各node NLLや確率を測定したものではない。','',
        'cloud v profile | 入力N 開始→後 | 中間N 開始→後 | 符号化低解像度N 開始→後 | 低解像度座標一致 | 保存点数一致 | 復号座標一致']
    for r in records:
        if r['status']!='verified':continue
        b,n=r['starting'],r['new']
        if r['profiles']not in (['prune_sibling'],['adjust_reverse'],['add_context']):continue
        lines.append(f"{r['cloud']} {r['voxel']} {r['profiles']} | {b['input_points']}→{n['input_points']} | {b['half_resolution_points']}→{n['half_resolution_points']} | "
                     f"{b['coded_quarter_resolution_points']}→{n['coded_quarter_resolution_points']} | {r['coarse_occupancy_equal']} | {r['counts_equal']} | {r['decoded_equal']}")
    verified=[r for r in records if r['status']=='verified'];invariant=[r for r in verified if r['input_grid_changed'] and r['decoded_equal']]
    lines += ['',f'{len(verified)}候補の保存点数を照合。入力Voxelが変化しても復号集合が一致した候補は{len(invariant)}件。',
        '同一親内のPrune置換では微細な削除位置を変えても粗い占有構造・保存点数が同じになり、最終復号が変わらない例がある。',
        'Addの再導入は保存点数も増やし、SRのtop-k採択数を変える。局所的な追加先の点→面距離だけでは復号後の追加点配置を保証できない。',
        'Addでは低解像度構造も変わるため、品質悪化の全てを点数増加だけに因果分解したとは主張しない。',
        '選択済み操作をより良い局所幾何位置に変えるだけでは不十分。粗い構造とSR復元点数を含む復号後RDへの影響が必要。',
        '今回の有限Actual oracleでもVoxel1.0の4方式/frameに両RD改善候補がなかった。選択器の順位改善だけで解決できる証拠はなく、今回生成した候補空間が主な制約。',
        'Networkの未測定全候補や他の連携編集の不可能性を示すものではない。']
    with (out/'native_state_analysis.txt').open('x')as f:f.write('\n'.join(lines)+'\n')
    save_json(out/'native_state_manifest.json',{str(p.name):sha256(p) for p in [out/'native_state_analysis.json',out/'native_state_analysis.txt']})
    print(out/'native_state_analysis.txt')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study',type=Path)
    parser.add_argument('--native-audit-only',action='store_true');a=parser.parse_args()
    if a.native_audit_only:native_state_audit(a.study);return
    root=a.study;out=root/'final_report';out.mkdir()
    pilot=load(root/'pilot_results.json');decision=load(root/'decision.json')
    previous=load(PREVIOUS/'validation9.json');current=load(root/'validation9.json') if(root/'validation9.json').exists() else None
    anchors=pilot['anchors'];starting={(r['gt'],r['voxel_size']):r for r in pilot['starting']}
    full={(r['gt'],r['voxel_size']):r for r in pilot['original']}
    policies=pilot['controls']+pilot['policies']+pilot['expanded']
    unique={(r['gt'],r['voxel_size'],tuple(p['profiles'])):r for p in policies for r in p['rows']}
    comparisons=[];oracle=[];decoded_hash_cache={}
    def decoded_hash(path):
        if path not in decoded_hash_cache:decoded_hash_cache[path]=rowhash(read_vertices(path)[0])
        return decoded_hash_cache[path]
    for (gt,v,profile),r in unique.items():
        b=starting[gt,v];f=full[gt,v];g=next(r for r in anchors[gt] if r['voxel_size']==v)
        q=scores(r,anchors[gt]);bq=scores(b,anchors[gt])
        both=q is not None and bq is not None and all(q[m]['log']<bq[m]['log'] for m in ('d1','d2'))
        dominates=r['bits']<=b['bits'] and all(r[m+'_psnr']>=b[m+'_psnr'] for m in ('d1','d2')) and (
            r['bits']<b['bits'] or any(r[m+'_psnr']>b[m+'_psnr'] for m in ('d1','d2')))
        same_coordinates=decoded_hash(r['codec']['decoded_path'])==decoded_hash(b['codec']['decoded_path'])
        comparison=dict(cloud=Path(gt).stem,gt=gt,voxel=v,profiles=profile,GT_bits=g['bits'],full_bits=f['bits'],starting_bits=b['bits'],bits=r['bits'],
            same_setting_C=100*(r['bits']/g['bits']-1),starting_C=100*(b['bits']/g['bits']-1),full_C=100*(f['bits']/g['bits']-1),
            delta_bits_vs_start=r['bits']-b['bits'],D1=r['d1_psnr'],D2=r['d2_psnr'],GT_D1=g['d1_psnr'],GT_D2=g['d2_psnr'],
            starting_D1=b['d1_psnr'],starting_D2=b['d2_psnr'],full_D1=f['d1_psnr'],full_D2=f['d2_psnr'],
            delta_D1=r['d1_psnr']-b['d1_psnr'],delta_D2=r['d2_psnr']-b['d2_psnr'],
            equal_quality=q,starting_equal_quality=bq,both_RD_improved=both,rate_and_both_quality_dominate=dominates,
            counts=r['operation_audit']['counts'],dependency_rejections=r.get('proposal_dependency_rejections',[]),
            input_grid_changed=r['grid_hash']!=b['grid_hash'],decoded_coordinate_set_equal_start=same_coordinates,
            all_stream_bytes_equal_start=(len(r['codec']['streams'])==len(b['codec']['streams']) and
                all(sha256(x)==sha256(y) for x,y in zip(r['codec']['streams'],b['codec']['streams']))),
            edited_geometry=r['edit_geometry'],measurement=r['file'],plan=r.get('replacement_plan'))
        comparisons.append(comparison)
    # Diagnostic finite oracle: only candidates already measured at this case,
    # never used as an uncharged per-Test selection rule.
    for gt,v in starting:
        choices=[r for r in comparisons if r['gt']==gt and r['voxel']==v and r['both_RD_improved']]
        best=min(choices,key=lambda r:sum(r['equal_quality'][m]['log'] for m in ('d1','d2'))) if choices else None
        oracle.append(dict(cloud=Path(gt).stem,voxel=v,measured_candidates=len([r for r in comparisons if r['gt']==gt and r['voxel']==v]),
                           joint_improving_candidates=len(choices),best_profiles=best['profiles'] if best else None,
                           best_point=best,scope='Validation finite Oracle only, NOT Network performance or BD-rate'))
    save_json(out/'candidate_comparisons.json',comparisons);save_json(out/'finite_oracle_diagnostic.json',oracle)
    w=openpyxl.Workbook();w.remove(w.active)
    def sheet(name,rows):
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));s.append(keys)
        for r in rows:
            values=[]
            for k in keys:
                x=r.get(k)
                if isinstance(x,(dict,list,tuple)):x=json.dumps(json_safe(x),ensure_ascii=False)
                if isinstance(x,str) and len(x)>32000:x='See raw JSON'
                values.append(x)
            s.append(values)
        s.freeze_panes='A2'
    sheet('Actual candidate RD',comparisons)
    sheet('Selection',[dict(profiles=p['profiles'],stage='pilot' if 'pilot'in p else 'screen',**(p['pilot'] if 'pilot'in p else p['screen'])) for p in policies])
    sheet('Finite oracle',oracle)
    sheet('GT Original Group9',[dict(r,series=kind) for c in previous['curves'] for kind in ('baseline','original','mine') for r in c[kind]])
    if current:sheet('Replacement9',[r for c in current['curves'] for r in c['mine']])
    checks=[];bdrows=[]
    collections=[('Previous',previous['curves'])]+([('Replacement',current['curves'])] if current else [])
    for split,curves in collections:
        for c in curves:
            fields=['original_BD','new_BD'] if split=='Previous' else ['new_BD']
            for field in fields:
                mine=c['original'] if field=='original_BD' else c['mine']
                for metric in ('d1','d2'):
                    for method,cls in [('akima',Akima1DInterpolator),('pchip',PchipInterpolator)]:
                        r=c[field][metric][method]
                        bdrows.append(dict(cloud=Path(c['gt']).stem,split=split,plan=field,metric=metric,**r))
                        if r['status']!='ok':continue
                        polys=[]
                        for rows in (c['baseline'],mine):
                            s=sorted(rows,key=lambda r:r[metric+'_psnr'])
                            polys.append(cls([r[metric+'_psnr'] for r in s],np.log10([r['bits'] for r in s])))
                        aa,bb=polys;lo,hi=r['psnr_low'],r['psnr_high']
                        knots=sorted(set([lo,hi]+[float(q) for p in polys for q in p.x if lo<q<hi]))
                        integ=sum(quad(lambda q:float(bb(q)-aa(q)),x,y,epsabs=1e-12)[0] for x,y in zip(knots[:-1],knots[1:]))
                        independent=100*math.expm1(math.log(10)*integ/(hi-lo))
                        error=abs(independent-r['bd_rate_percent']);assert error<1e-8
                        checks.append(dict(cloud=c['gt'],split=split,field=field,metric=metric,method=method,error_percentage_points=error))
    sheet('BD rates',bdrows);sheet('Decision',[decision])
    coverage=load(root/'coverage_protocol.json') if(root/'coverage_protocol.json').exists() else None
    cost_roots=[Path(coverage['parent']),root] if coverage else [root]
    costs=[dict(file=str(p),**load(p)) for folder in cost_roots for p in folder.glob('pilot_timings*.json')];sheet('Measured costs',costs)
    w.save(out/'results.xlsx');save_json(out/'integration_checks.json',checks)
    lines=['凍結モデルの近傍Voxel操作置換Actual実験（2026-12-01）','',
        '42.pth固定、新規訓練なし、AE0/SR2。元のNetwork Planと前回のAdd.right+Adjust.all無効化Planを再利用。',
        '候補生成の幾何・parent occupancy proxyはActual値ではない。採否は最終点群全体のActual bitsと復号D1/D2で判定。',
        'PSNRは元GT基準、pc_error resolution=1023、共通GT法線、bpp分母は元GT点数。全stream bytesを集計、wrapper584bits込み。',
        'PSNR=10log10(3×1023²/symmetric_MSE)。pc_error dropdups=2。法線はGTのKNN16推定で、先行論文の公式CTC法線ではない。',
        '数値の表示のみ丸め。PSNRの許容一致・外挿・任意RD傾き・事後的RD点除外なし。','',
        '全域9点BD-rate（今回と同じValidation2フレーム。探索済み、独立Testではない）',
        'Plan | D1 Akima[%] | D2 Akima[%] | D1 PCHIP[%] | D2 PCHIP[%]']
    for name,curves,field in [('元全操作',previous['curves'],'original_BD'),('前回グループ無効化',previous['curves'],'new_BD')]+(
            [('今回置換',current['curves'],'new_BD')] if current else []):
        vals=[]
        for method in ('akima','pchip'):
            for m in ('d1','d2'):
                results=[c[field][m][method] for c in curves]
                vals.append(f"{np.mean([r['bd_rate_percent'] for r in results]):+.6f}" if all(r['status']=='ok' for r in results) else '計算不可')
        lines.append(name+' | '+' | '.join(vals))
    if not current:lines.append('今回置換 | 未計測：予備ゲート不成立。3点の結果をBD-rateとは呼ばない。')
    lines += ['', '予備規則ごとの評価（2フレーム×Voxel1/2/3）',
              'profiles | 採用可能 | D1平均log-rate差 | D2平均log-rate差 | 開始Planの符号量削減効果維持率']
    for p in pilot['expanded']:
        r=p['pilot'];lines.append(f"{p['profiles']} | {r['eligible']} | {r.get('mean_log_change',{}).get('d1')} | {r.get('mean_log_change',{}).get('d2')} | {r.get('starting_bit_saving_retained')}")
    eligible=[p for p in pilot['expanded'] if p['pilot']['eligible']]
    diagnostic=min(eligible or pilot['expanded'],key=lambda p:p['pilot']['objective'])
    chosen=tuple(decision.get('profiles',diagnostic['profiles']))
    lines += ['', '今回の固定選択候補（不採用なら診断のみ）: '+str(chosen),
        'cloud / voxel | GT bits | 元全Plan bits | 開始Plan bits | 候補bits | 同条件C[%] | D1[GT/開始/候補] | D2[GT/開始/候補] | 同品質D1/D2[%]']
    for r in comparisons:
        if tuple(r['profiles'])!=chosen:continue
        q=r['equal_quality'];quality='範囲外' if q is None else f"{q['d1']['percent']:+.5f}/{q['d2']['percent']:+.5f}"
        lines.append(f"{r['cloud']} / {r['voxel']} | {r['GT_bits']} | {r['full_bits']} | {r['starting_bits']} | {r['bits']} | {r['same_setting_C']:+.6f} | "
                     f"{r['GT_D1']}/{r['starting_D1']}/{r['D1']} | {r['GT_D2']}/{r['starting_D2']}/{r['D2']} | {quality}")
    lines += ['', '悪い操作の近傍に良い操作があったか（点単位の有限Oracle診断）']
    for r in oracle:
        lines.append(f"{r['cloud']} v={r['voxel']}: 両RD改善 {r['joint_improving_candidates']}/{r['measured_candidates']} 候補、最良 {r['best_profiles']}")
    dominated=[r for r in comparisons if r['rate_and_both_quality_dominate']]
    lines.append('bits非増加かつD1/D2非悪化の実測候補数: '+str(len(dominated)))
    invariant=[r for r in comparisons if r['input_grid_changed'] and r['decoded_coordinate_set_equal_start']]
    lines.append('入力Voxel集合が変わったのに最終復号座標集合が完全一致した候補数: '+str(len(invariant)))
    lines.append('この一致は点順序を除いた全座標で検査。stream bytesの一致とは別であり、PSNRの表示桁による一致判定ではない。')
    save_json(out/'decoded_invariance.json',invariant)
    lines += ['', '候補生成・選択の制約',
        'Add: 無効化した右側Addの別siblingまたは26近傍空Voxel。幾何proxyを元追加先以下に限定。',
        'Adjust: 元の優先順先頭25%の同じ要求元を使い元方向/逆/直交/別の幾何方向を比較。衝突で実行数は異なり得る。',
        'Prune: 元Pruneのproxy影響が大きい先頭25%を同parent/26近傍で置換。件数維持。',
        '元の選択済みPrune位置の外を探索したが、保存されていない全内部poolの外と断定しない。',
        '連携: Pruneと近傍Addを一体の合法Adjustへ分解。各軸1Voxel以内、1移動と課金。全操作上限は元Plan以下。',
        '候補間の衝突は最終replayで除外し、棄却前後をPlan JSONに保存。単独効果の加算では評価しない。',
        '各ケースで最良の候補が違えば固定規則の適応性も制約。Actual有限Oracleでも改善候補がなければ今回の候補生成空間が制約。',
        '全候補空間の最適性、Networkの学習能力一般、未測定の個別操作の効果はこの小実験では断定できない。','',
        '推論方式と追加bits',
        '採用規則があればValidationのみで固定した局所置換器。未知点群のNN PlanとGTから生成し、推論時Actual候補選択なし。',
        'GTはEncoderでのみ利用。最終点群自体を実符号化するため置換規則/候補番号のDecoder伝送は不要、追加index bits=0。',
        '尺度・原点などの既存584bitsはBaseline/MINE双方で課金済み。GT補正をDecoderへ無伝送で渡す方式ではない。',
        'これは学習済みNetwork単独の性能向上ではなく、凍結Network＋独立したEncoder側幾何/構造置換規則の実験。',
        '', '目標までの不足量']
    if current:
        for m,target in [('d1',-2.135),('d2',-2.498)]:
            v=current['means']['new_BD'][m]
            if v is not None:lines.append(f'{m}: 参考目標との差 {v-target:+.6f} percentage points。品質を固定して全点一律にbitsを追加変化させる仮定なら {100*((1+target/100)/(1+v/100)-1):+.6f}% が必要。')
    else:
        lines.append('新方式BD-rate未測定のためBD不足量は未確定。以下は候補点単位の必要追加bits診断であり、BD-rateではない。')
        for r in comparisons:
            if tuple(r['profiles'])!=chosen or r['equal_quality'] is None:continue
            extra={m:100*((1+t/100)/(1+r['equal_quality'][m]['percent']/100)-1) for m,t in [('d1',-2.135),('d2',-2.498)]}
            lines.append(f"{r['cloud']} v={r['voxel']}: 同品質参考rateに対して必要な追加bits変化[%] {extra}")
    lines += ['先行研究と評価フレーム・Native RD条件・法線が一致しておらず、参考目標との差で先行研究超えは主張しない。',
              '', '実測コスト・保護', json.dumps(decision,ensure_ascii=False),json.dumps(costs,ensure_ascii=False)]
    measured=[load(p) for folder in cost_roots for p in (folder/'measurements').glob('*/measurement.json')]
    for r in measured:
        c=r['codec'];assert sum(Path(s).stat().st_size*8 for s in c['streams'])==r['bits']
        assert c['sopa_main_bits']+c['slne_side_bits']+c['wrapper_bits']==r['bits']
        assert c['slne_side_bits']==0 and c['wrapper_bits']==584
    protected=load(root/'protected_extended.json');changed=[p for p,h in protected.items() if sha256(p)!=h];assert not changed,changed
    lines.append(f'保護対象{len(protected)}ファイルのSHA256不変。新規encode {sum(r["actual_encodes"] for r in costs)}回。新規推論 {sum(r["inferences"] for r in costs)}回。新規訓練0。')
    if coverage:lines.append('Voxel2での順位だけでAddを除外せず、Voxel1/3のAdd置換を4件追加確認した。初回の上位2方式・組合せと追加確認は別ログに保存。')
    lines.append('全候補の位置・方向はgeneration/*.json、最終合法Planはreplacement_plans/*.json、stream/復号点群/pc_error生ログはmeasurements/。')
    lines.append('再現: python -B experiments/route4_local_replacement.py --output NEW_DIRECTORY')
    lines.append('再集計のみ: python -B experiments/route4_local_replacement_report.py STUDY_DIRECTORY （final_reportが未作成の場合）')
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for i,c in enumerate(previous['curves']):
        for j,m in enumerate(('d1','d2')):
            ax=axes[i,j]
            for series,label in [('baseline','GT'),('original','Original full Plan'),('mine','Starting group Plan')]:
                s=sorted(c[series],key=lambda r:r[m+'_psnr']);x=np.array([r[m+'_psnr'] for r in s]);y=np.array([r['bpp'] for r in s])
                xx=np.linspace(x.min(),x.max(),500);ax.plot(xx,10**Akima1DInterpolator(x,np.log10(y))(xx),label=label);ax.scatter(x,y,s=12)
            candidate=([r for cc in current['curves'] if cc['gt']==c['gt'] for r in cc['mine']] if current else [r for r in diagnostic['rows'] if r['gt']==c['gt']])
            ax.scatter([r[m+'_psnr'] for r in candidate],[r['bpp'] for r in candidate],marker='x',s=40,label='Replacement9' if current else 'Diagnostic pilot3 (not BD)')
            ax.set(title=Path(c['gt']).stem,xlabel=m.upper()+' PSNR [dB]',ylabel='bits / Original GT point');ax.grid(alpha=.3);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'RD_comparison.png',dpi=170);plt.close(fig)
    save_json(out/'manifest.json',{str(p.relative_to(out)):sha256(p) for p in out.iterdir() if p.is_file()})
    print(out)


if __name__=='__main__':main()
