"""Small, budgeted quality-target voxel-size pilot with a frozen Route4 model.

No training, production edits, or extrapolation. All original RD observations
are retained; Pareto envelopes are explicit, symmetric diagnostic comparators.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
import openpyxl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.route4_frozen_rd.runner import Study,initial,VALIDATION,CHECKPOINTS,digest,rowhash
from experiments.route4_frozen_rd.common import grid,compose
from utils.bdrate.io import save_json,sha256

ARCHIVE=Path('/data/maejima/log/independent_experiments/20261129_route4_frozen_rd_d7dsungc/study_v2')
NOMINAL=[1.5,2.,3.]
FACTORS=[.90,.95,1.]
OLD_VOXELS=[1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.]


def write_report(folder):
    """Summarize saved values only; never performs additional encodes."""
    observations=json.loads((folder/'observations.json').read_text())
    raw=json.loads((folder/'raw_points.json').read_text())
    decision=json.loads((folder/'decision.json').read_text())
    targets=[];envelopes={};gaps=[]
    for gt in VALIDATION:
        ground={r['voxel_size']:r for r in raw['GT']if r['gt']==gt}
        mine={r['voxel_size']:r for r in raw['original_MINE9'][gt]}
        mine.update({r['voxel_size']:r for r in raw['MINE']if r['gt']==gt})
        paired=sorted(set(ground)&set(mine))
        envelopes[gt]=dict(common_measured_voxels=paired,GT={},MINE={})
        for method,lookup in [('GT',ground),('MINE',mine)]:
            for metric in ('d1','d2'):
                ordered=sorted([lookup[v]for v in paired],key=lambda r:(r[metric+'_psnr'],-r['bits']))
                kept=[];discarded=[];best=float('inf')
                for r in reversed(ordered):
                    record=dict(voxel_size=r['voxel_size'],bits=r['bits'],PSNR=r[metric+'_psnr'],file=r['file'])
                    if r['bits']<best:kept.append(record);best=r['bits']
                    else:discarded.append(record)
                envelopes[gt][method][metric]=dict(nodes=list(reversed(kept)),dominated=discarded,
                    rule='Same symmetric measured-point dominance rule; raw observations retained; no BD computed')
        for n in NOMINAL:
            reference=ground[n]
            feasible=lambda r:r['d1_psnr']>=reference['d1_psnr']and r['d2_psnr']>=reference['d2_psnr']
            b=min([r for r in ground.values()if feasible(r)],key=lambda r:r['bits'])
            candidates=[measured for measured in raw['MINE']if measured['gt']==gt and
                measured['voxel_size']in [round(n*f,10)for f in FACTORS]and feasible(measured)]
            m=min(candidates,key=lambda r:r['bits'])if candidates else None
            targets.append(dict(cloud=Path(gt).stem,target_voxel=n,GT_voxel=b['voxel_size'],GT_bits=b['bits'],
                GT_D1=b['d1_psnr'],GT_D2=b['d2_psnr'],MINE_voxel=m['voxel_size']if m else None,
                MINE_bits=m['bits']if m else None,MINE_D1=m['d1_psnr']if m else None,MINE_D2=m['d2_psnr']if m else None,
                rate_increase_lower_bound_percent=100*(m['bits']/b['bits']-1)if m else None,
                meaning='All three measured MINE candidates allowed; additional unmeasured GT options can only lower the feasible GT minimum, so a positive increase cannot turn into a gain'))
    for r in observations:
        if not r['same_voxel_GT_measured']:continue
        for metric,target in [('d1',-2.135),('d2',-2.498)]:
            c=r['fair_GT_envelope'][metric]
            if c['status']=='ok':gaps.append(dict(cloud=r['cloud'],voxel=r['MINE_voxel'],metric=metric,
                pointwise_equal_quality_percent=c['equal_quality_percent'],reference_target_percent=target,
                additional_bits_change_percent=100*((1+target/100)/(1+c['equal_quality_percent']/100)-1),
                scope='Pointwise diagnostic only, NOT a measured BD-rate or the BD-rate target gap'))
    save_json(folder/'symmetric_envelopes.json',envelopes);save_json(folder/'all_MINE_target_bounds.json',targets)
    save_json(folder/'pointwise_reference_gaps.json',gaps)
    w=openpyxl.load_workbook(folder/'results.xlsx')
    for name,items in [('All MINE quality target bounds',targets),('Pointwise reference gaps',gaps)]:
        s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in items for k in r));s.append(keys)
        for r in items:s.append([r.get(k)for k in keys])
        s.freeze_panes='A2'
    w.save(folder/'complete_results.xlsx')
    lines=['2026-11-30 品質一致型Voxel Size予備実験：42.pth、AE0/SR2、全Add/Prune/Adjust',
        '結論：品質の回復は確認したが、6個の元GT品質目標を満たす最小MINE bitsは既存GTより大きかった。',
        '新規ActualはMINE12回+GT8回=20回で終了。新規訓練なし、探索拡大・独立テスト・新方式BD-rate計測は行わない。',
        'GT未測定4条件は同一条件比較未成立として保存。両者の実測Voxel集合を揃えた13点/frameの対称包絡線も保存した。',
        '', '品質目標D1/D2を両方満たす最小MINE（0.90/0.95/1.00全候補から選択）:',
        'cloud | GT voxel | MINE voxel | GT bits | MINE bits | GT D1/D2 | MINE D1/D2 | bits増加率の下限[%]']
    for r in targets:
        lines.append(f"{r['cloud']} | {r['GT_voxel']} | {r['MINE_voxel']} | {r['GT_bits']} | {r['MINE_bits']} | "
            f"{r['GT_D1']:.4f}/{r['GT_D2']:.4f} | {r['MINE_D1']:.4f}/{r['MINE_D2']:.4f} | {r['rate_increase_lower_bound_percent']:.6f}")
    lines+=['','GTに未測定の候補も許せばGT側の最小bitsは下がる可能性がある。上の増加率が改善へ逆転することはない。',
        'これは6個の品質目標・今回の離散候補集合についての判定であり、全Voxel Sizeや連続RD曲線の不可能性の証明ではない。','',
        '全MINE候補：同一条件Cと同一品質D1/D2の差を区別（正は悪化）',
        'cloud | GT目標voxel | MINE voxel | 同一条件C[%] | 同品質D1[%] | 同品質D2[%] | 同voxel GT実測']
    for r in observations:
        c=r['same_setting_C_percent'];text='未測定'if c is None else f'{c:.6f}'
        lines.append(f"{r['cloud']} | {r['nominal_GT_voxel']} | {r['MINE_voxel']} | {text} | "
            f"{r['equal_quality_d1_percent']:.6f} | {r['equal_quality_d2_percent']:.6f} | {r['same_voxel_GT_measured']}")
    lines+=['','同品質差は測定済みGTのPCHIP log10(bits)包絡線に対する点単位の値。未paired4条件は公平な改善確定に使わない。',
        'lootの1.35は両指標が負に見えるが同voxel GTは未測定で、もう一方のValidationフレームでは両指標が悪化した。',
        'GTとMINEの設定を変えても、BD-rate自体が既に同一PSNRのrateを比較する指標である。',
        '細かい量子化による品質回復にはrate増加が伴い、同条件の約3〜5%削減だけではそれを相殺できなかった。',
        'また量子化配置とNative復号により、Voxel Sizeを少し小さくしてもPSNRが単調改善するとは限らなかった。','',
        '先行参考D1 −2.135%、D2 −2.498%に対する今回のBD-rate不足量は未算出（BD-rate未測定）。',
        'pointwise_reference_gaps.json/Excelの不足量は点単位の数学診断であり、BD-rateや先行研究超えではない。',
        '法線・Codec条件は前回と同じ。公式CTCや先行論文と同一の評価条件での優位性は主張しない。','',
        '再現：python -B experiments/route4_quality_match.py --output NEW_DIRECTORY',
        '既存Route/Codec/checkpoint/logは変更しない。小数Voxelの検査は元Networkの整数格子を直接参照し、PSNR丸めは行わない。',
        '最初の検査エラーで完了した推論を再利用しており、Actual符号化のやり直しはない。',
        'complete_results.xlsxにGT/MINE各bits、D1/D2、同一条件/同品質比較、品質目標と判断を保存。',
        'raw_points.json、symmetric_envelopes.json、各bitstream/復号PLY/pc_errorログが独立出力先に残る。']
    with (folder/'report.txt').open('x')as f:f.write('\n'.join(lines)+'\n')


def refine_midpoint(parent):
    """Four additional encodes, only at the Validation-promising 1.9--2 gap."""
    folder=parent.parent/'refine_1p95'
    if not folder.exists():
        initial(folder)
        for name in ('normal_convention_v2.json','metric_release_control.json'):shutil.copyfile(ARCHIVE/name,folder/name)
        save_json(folder/'refinement_protocol.json',dict(parent_pilot=str(parent),voxel=1.95,AE=0,SR=2,checkpoint='42',
            extra_encodes=4,reason='At fixed nominal2 PSNR, measured-curve interpolation improves vs original MINE in both frames and both metrics',
            scope='Only a promising Validation region, not global BD-rate improvement or Test-based tuning'))
    else:
        protocol=json.loads((folder/'refinement_protocol.json').read_text())
        if protocol['voxel']!=1.95 or protocol['parent_pilot']!=str(parent):raise RuntimeError('Existing refinement protocol differs')
    raw=json.loads((parent/'raw_points.json').read_text());study=Pilot(folder);pairs=[]
    try:
        for gt in VALIDATION:
            g=study.measure(gt,1.95,True);m=study.measure(gt,1.95)
            reference=next(r for r in raw['GT']if r['gt']==gt and r['voxel_size']==2.)
            anchor=[r for r in raw['GT']if r['gt']==gt]+[g]
            pair=dict(gt=gt,GT=g,MINE=m,nominal_reference=reference,same_setting_C=100*(m['bits']/g['bits']-1),
                rate_vs_nominal=100*(m['bits']/reference['bits']-1),matched_quality=compare(m,anchor,True),
                quality_target_met=bool(m['d1_psnr']>=reference['d1_psnr']and m['d2_psnr']>=reference['d2_psnr']))
            pairs.append(pair);print('REFINEMENT',Path(gt).stem,json.dumps({k:v for k,v in pair.items()if k not in ('GT','MINE','nominal_reference')}),flush=True)
        advance=all(r['quality_target_met']and r['rate_vs_nominal']<0 and
            all(r['matched_quality'][q].get('equal_quality_percent',1)<0 for q in ('d1','d2'))for r in pairs)
        save_json(folder/'results.json',dict(pairs=pairs,advance=advance,BD_rate=None,
            decision='Actual quality-target improvement confirmed; full Validation required'if advance else'No confirmed joint quality-target rate reduction; stop refinement'))
    finally:study.close()


def finish(parent):
    """Final report from saved pilot/refinement data, with no new computation."""
    refine=parent.parent/'refine_1p95';result=json.loads((refine/'results.json').read_text())
    if result['advance']:raise RuntimeError('Do not write a failure conclusion for a successful refinement')
    out=parent.parent/'final_report';out.mkdir()
    w=openpyxl.load_workbook(parent/'complete_results.xlsx');s=w.create_sheet('Refinement1.95')
    rows=[]
    for pair in result['pairs']:
        g,m,b=pair['GT'],pair['MINE'],pair['nominal_reference']
        r=dict(cloud=Path(pair['gt']).stem,GT_voxel=1.95,MINE_voxel=1.95,GT_bits=g['bits'],MINE_bits=m['bits'],
            GT_D1=g['d1_psnr'],MINE_D1=m['d1_psnr'],GT_D2=g['d2_psnr'],MINE_D2=m['d2_psnr'],
            same_setting_C_percent=pair['same_setting_C'],nominal_GT_voxel=2.,nominal_GT_bits=b['bits'],
            nominal_GT_D1=b['d1_psnr'],nominal_GT_D2=b['d2_psnr'],rate_vs_nominal_percent=pair['rate_vs_nominal'],
            quality_target_met=pair['quality_target_met'])
        for metric,target in [('d1',-2.135),('d2',-2.498)]:
            value=pair['matched_quality'][metric]['equal_quality_percent'];r['equal_quality_'+metric+'_percent']=value
            r['extra_bits_for_pointwise_reference_'+metric+'_percent']=100*((1+target/100)/(1+value/100)-1)
        rows.append(r)
    keys=list(rows[0]);s.append(keys)
    for r in rows:s.append([r[k]for k in keys])
    costs=[]
    for folder in (parent,refine):
        for file in folder.glob('*timings*.json'):costs.append(dict(folder=folder.name,file=file.name,**json.loads(file.read_text())))
    s=w.create_sheet('All measured costs');keys=list(dict.fromkeys(k for r in costs for k in r));s.append(keys)
    for r in costs:s.append([r.get(k)for k in keys])
    w.save(out/'results.xlsx');save_json(out/'refinement_comparison.json',rows);save_json(out/'costs.json',costs)
    protected=json.loads((parent/'protected_sources.json').read_text())
    changed=[p for p,h in protected.items()if sha256(p)!=h]
    if changed:raise RuntimeError('Protected file changed')
    encodes=sum(r.get('actual_encodes',0)for r in costs)
    if encodes!=24:raise RuntimeError('Unexpected encode count: '+str(encodes))
    save_json(out/'integrity.json',dict(protected_files=len(protected),changed=changed,pilot_encodes=20,additional_encodes=4,
        total_evaluation_encodes=encodes,BD_rate_measured=False,independent_test_run=False))
    lines=['品質一致型Voxel Size：最終予備検証結果（2026-11-30）','',
        '42.pth、AE=0/SR=2、元のAdd/Prune/Adjustを維持。新規訓練・既存Route/Codec/checkpointの変更なし。',
        '予備20回（MINE12+GT8）＋有望な2.0付近の1.95だけ追加4回で終了。既存値を再利用し、大規模実験は再実行していない。',
        '結論：品質回復とD1の局所改善はあるが、D2を含む公平な符号量削減を両Validationフレームで確認できなかった。',
        '1.95の追加結果でもD2同品質rateは正。独立テスト・全品質範囲の新方式BD-rate測定へは進まない。','',
        '追加1.95の実測（同一条件Cと同品質差は別指標、負が改善）:',
        'cloud | GT bits | MINE bits | GT D1/D2 | MINE D1/D2 | 同条件C[%] | 同品質D1[%] | 同品質D2[%]']
    for r in rows:lines.append(f"{r['cloud']} | {r['GT_bits']} | {r['MINE_bits']} | {r['GT_D1']:.4f}/{r['GT_D2']:.4f} | "
        f"{r['MINE_D1']:.4f}/{r['MINE_D2']:.4f} | {r['same_setting_C_percent']:.6f} | {r['equal_quality_d1_percent']:.6f} | {r['equal_quality_d2_percent']:.6f}")
    lines+=['','GT Voxel=2.0の品質目標に対する結果:',
        'cloud | GT2 bits | MINE1.95 bits | D1差[dB] | D2差[dB] | rate差[%] | 両品質を達成']
    for r in rows:lines.append(f"{r['cloud']} | {r['nominal_GT_bits']} | {r['MINE_bits']} | "
        f"{r['MINE_D1']-r['nominal_GT_D1']:+.4f} | {r['MINE_D2']-r['nominal_GT_D2']:+.4f} | {r['rate_vs_nominal_percent']:+.6f} | {r['quality_target_met']}")
    lines+=['','原因・限界:',
        '・細かい量子化でPSNRが回復してもbitsが増える。GTも同じ量子化候補で評価すると、MINEの同条件約3〜4%削減がそのまま同品質の利益にはならない。',
        '・BD-rateは元々GT/MINEで異なる圧縮条件の同一PSNRを比較する。品質を合わせるためのVoxel変更だけでBD改善が保証されるものではない。',
        '・2.0付近の固定品質補間では従来MINEより相対改善が見られたため、1.95だけ追加検証した。予備の全体ゲートと局所的な追加判断は区別する。',
        '・1.95ではlongdressのD2がGT2目標未達、lootは両目標を達成するがbitsが+2.347%となった。',
        '・任意の連続Voxel Sizeで不可能という証明ではない。今回の限定候補では参考BD-rateへの到達を実証できなかった。',
        '・D1 −2.135%、D2 −2.498%へのBD-rate不足量は未算出。全品質範囲のBD-rateは未測定である。',
        '  Excelの追加bits必要量は点単位の数学診断であり、BD-rateや論文との差ではない。','',
        '公平性・保存:',
        '・予備のGT未測定4条件は同一条件比較を未成立として残した。推測値・PSNR丸め・外挿なし。',
        '・予備では同じ13条件/frameについてGT/MINEの対称Pareto包絡線を保存。1.95追加はGTも実測し、14条件のGT包絡線で評価した。',
        '・全Raw点を保存し、非劣点抽出は両者同じ支配規則による診断。都合のよい点を除いたBD-rateは作っていない。',
        '・Voxel Sizeは既存64bit scaleフィールド、原点192bitsを含む584bit wrapper内に記録済み。候補番号は復号に不要。全stream bytesを課金。',
        '・Original GT対実復号点群のMPEG D1/D2。bpp分母はOriginal GT点数、法線・peak・重複処理は前回と共通。',
        '・保存済みRoute4値の再利用前にモデル・推論ソース・Native codec重み・GTのSHA整合を確認。',
        '・先行研究と同じフレーム・法線・RD条件の比較ではなく、参考値との優劣は主張しない。',
        '・新規コードはexperiments/route4_quality_match.pyのみ。予備・追加・失敗試行の出力を別々に保存し、既存ログを上書きしない。','',
        '再現コマンド（myNet、myOA環境、出力先は新規パス）:',
        'PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B experiments/route4_quality_match.py --output NEW_DIRECTORY',
        '局所的な相対改善が確認された場合だけ: python -B experiments/route4_quality_match.py --refine-parent NEW_DIRECTORY',
        '既存結果の再集計のみ: python -B experiments/route4_quality_match.py --report-parent NEW_DIRECTORY']
    with (out/'report.txt').open('x')as f:f.write('\n'.join(lines)+'\n')
    save_json(out/'manifest.json',{p.name:sha256(p)for p in out.iterdir()if p.is_file()})
    print('FINAL_REPORT',out,flush=True)


class Pilot(Study):
    def __init__(self,folder):
        super().__init__(folder,'pilot');self.reuse={};self.reused=0
        previous=json.loads((ARCHIVE/'protected_before.json').read_text())
        keys=[ROOT/p for p in ('models/network.py','models/modules/voxel_edit_controller.py','test.py',
            'models/utils/config/args.py','utils/bdrate/grid_route.py')]+[CHECKPOINTS/'42.pth']
        if any(sha256(p)!=previous.get(str(p))for p in keys):raise RuntimeError('Archived Route4 implementation/checkpoint changed')
        if self.protocol['native_weights']!=json.loads((ARCHIVE/'protocol.json').read_text())['native_weights']:
            raise RuntimeError('Archived codec weights changed')
        rows=json.loads((ARCHIVE/'pilot_normals_v2.json').read_text())
        for p in sorted(ARCHIVE.glob('select*records.jsonl')):
            rows.extend(json.loads(l)for l in p.read_text().splitlines()if l.strip())
        for r in rows:
            if r['gt']not in VALIDATION or r.get('phase')!=[0,0,0]or r['voxel_size']not in OLD_VOXELS:continue
            baseline=bool(r.get('baseline'))
            if not baseline and (str(r.get('checkpoint'))!='42' or r.get('strength')!=1 or r.get('families')!=['Add','Prune','Adjust']):continue
            if r['gt_sha256']!=sha256(r['gt']):raise RuntimeError('Archived GT hash changed')
            self.reuse[r['gt'],r['voxel_size'],baseline]=r
    def normals(self,gt):return ARCHIVE/'normals_consistent'/Path(gt).stem/'normals.ply'
    def metric_gt(self,gt):return ARCHIVE/'metric_references'/(Path(gt).stem+'.ply')
    def plan(self,gt,voxel,phase=(0,0,0),checkpoint='42'):
        # Read the original worker's HARD INTEGER output, not physical/v.
        # Decimal voxel sizes make that redundant divide numerically inexact.
        from utils.bdrate.io import read_vertices
        from utils.bdrate.grid_route import network_output
        import utils.bdrate.runner as legacy
        cp=CHECKPOINTS/(checkpoint+'.pth')
        key=digest(dict(gt=sha256(gt),voxel=voxel,phase=phase,checkpoint=sha256(cp)))
        folder=self.folder/'inference'/key
        folder.parent.mkdir(parents=True,exist_ok=True)
        if (folder/'plan.json').exists():return json.loads((folder/'plan.json').read_text())
        started=time.perf_counter();recovered=(folder/'route4_provenance.json').exists()
        if not recovered:
            original=legacy.run_command
            def capture(command,*a,**k):
                command=list(command)
                if Path(command[1]).name=='inference_worker.py':command[1]=str(ROOT/'experiments/route4_frozen_rd/capture_worker.py')
                return original(command,*a,**k)
            legacy.run_command=capture
            try:network_output(self.args,Path(gt),folder,str(cp),dict(voxel_size=voxel,scale_ae=0,scale_sr=2),legacy._network_output)
            finally:legacy.run_command=original
        provenance=json.loads((folder/'route4_provenance.json').read_text())
        hard=read_vertices(provenance['network_output'])[0]
        if not np.array_equal(hard,np.rint(hard)):raise ValueError('Native Network hard output is not integral')
        files=list((folder/'network').glob('captured_plan_*.json'))
        if len(files)!=1:raise ValueError('Expected exactly one original Route4 Plan')
        plan=json.loads(files[0].read_text());edited,audit=compose(grid(self.xyz(gt),voxel,phase)[0],plan['candidates'])
        if rowhash(edited)!=rowhash(hard):raise ValueError('Original Plan replay differs from Network integer output')
        plan.update(gt=gt,voxel_size=voxel,phase=list(phase),checkpoint=str(cp),checkpoint_sha256=sha256(cp),
            full_grid_hash=rowhash(hard),replay_audit=audit,inference_seconds=time.perf_counter()-started,
            recovered_existing_inference=recovered,full_replay_equals_Route4=True,file=str(folder/'plan.json'))
        save_json(folder/'plan.json',plan);self.fresh['inferences']+=1
        return plan
    def measure(self,gt,v,baseline=False):
        key=(gt,v,baseline)
        if key in self.reuse:
            self.reused+=1
            return dict(self.reuse[key],measurement_reused=True)
        if self.fresh['actual_encodes']>=20:raise RuntimeError('Pilot new-encode budget exhausted')
        return super().measure(gt,v,baseline=baseline,checkpoint='42',label='GT'if baseline else'MINE')


def compare(row,anchor,envelope=False):
    output={}
    for m in ('d1','d2'):
        ordered=sorted(anchor,key=lambda r:r[m+'_psnr'])
        removed=[]
        if envelope:
            # Keep a point iff no equal/higher quality measurement has <=bits.
            # Both methods use this SAME rule. Raw points remain in all outputs.
            keep=[];best=float('inf')
            for r in reversed(ordered):
                if r['bits']<best:keep.append(r);best=r['bits']
                else:removed.append(r['file'])
            ordered=list(reversed(keep))
        q=np.array([r[m+'_psnr']for r in ordered]);b=np.array([r['bits']for r in ordered])
        if np.any(np.diff(q)<=0)or np.any(np.diff(b)<=0):
            output[m]=dict(status='invalid',reason='Nonmonotonic/duplicate measured anchor');continue
        value=row[m+'_psnr']
        if not q[0]<=value<=q[-1]:
            output[m]=dict(status='outside',reason='No extrapolation');continue
        eq=10**float(PchipInterpolator(q,np.log10(b))(value))
        output[m]=dict(status='ok',GT_bits_at_quality=eq,equal_quality_percent=100*(row['bits']/eq-1),
            log_rate_delta=math.log10(row['bits']/eq),dominated_anchor_files=removed,anchor_points=len(ordered))
    return output


def run(folder,resume=False):
    if not resume:
        initial(folder)
        for name in ('normal_convention_v2.json','metric_release_control.json'):shutil.copyfile(ARCHIVE/name,folder/name)
        protect=json.loads((folder/'protected_before.json').read_text())
        protect[str(CHECKPOINTS/'42.pth')]=sha256(CHECKPOINTS/'42.pth')
        for p in [ROOT/'train.py',ROOT/'test.py',ROOT/'test_BDrate.py',ROOT/'models/network.py',ROOT/'models/utils/config/args.py']:
            protect[str(p)]=sha256(p)
        save_json(folder/'protected_sources.json',protect)
        save_json(folder/'pilot_protocol.json',dict(validation=VALIDATION,checkpoint=str(CHECKPOINTS/'42.pth'),AE=0,SR=2,
        nominal_voxels=NOMINAL,multipliers=FACTORS,full_Add_Prune_Adjust=True,new_encode_cap=20,
        GT_new_schedule='0.95 at all three nominal sizes, then 0.90 at nominal2; fixed BEFORE Actual measurements',
        budget_note='12 new MINE + 8 new GT. Four remaining GT conditions are pending, not fabricated. No fair claim uses an unpaired condition.',
        candidate_gate='All six quality targets feasible; mean target-rate gain negative; both mean matched-quality envelope deltas negative and better than original Route4',
        fairness='Primary candidate set includes a MINE condition only when GT at the SAME voxel size is measured; symmetric Pareto rule, all raw points retained',
        no_new_training=True,no_Prunе_only=True,no_PSNR_tolerance=True))
    protect=json.loads((folder/'protected_sources.json').read_text())
    study=Pilot(folder);start=time.perf_counter()
    try:
        anchors={gt:[study.measure(gt,v,True)for v in OLD_VOXELS]for gt in VALIDATION}
        mine_old={gt:[study.measure(gt,v,False)for v in OLD_VOXELS]for gt in VALIDATION}
        measured={};gt_measured={(gt,r['voxel_size']):r for gt,a in anchors.items()for r in a}
        for gt in VALIDATION:
            for nominal in NOMINAL:
                for factor in FACTORS:
                    v=round(nominal*factor,10)
                    measured[gt,nominal,factor]=study.measure(gt,v)
                    print('MINE',Path(gt).stem,nominal,factor,'bits',measured[gt,nominal,factor]['bits'],flush=True)
        gt_schedule=[(gt,n,.95)for gt in VALIDATION for n in NOMINAL]+[(gt,2.,.9)for gt in VALIDATION]
        for gt,n,f in gt_schedule:
            v=round(n*f,10);gt_measured[gt,v]=study.measure(gt,v,True)
            print('GT',Path(gt).stem,v,'bits',gt_measured[gt,v]['bits'],flush=True)
        fair_anchor={gt:[r for (g,v),r in gt_measured.items()if g==gt]for gt in VALIDATION}
        rows=[];selections=[]
        for (gt,n,f),r in measured.items():
            same=gt_measured.get((gt,r['voxel_size']));nom=gt_measured[gt,n]
            row=dict(cloud=Path(gt).stem,nominal_GT_voxel=n,MINE_voxel=r['voxel_size'],multiplier=f,
                nominal_GT_bits=nom['bits'],MINE_bits=r['bits'],nominal_GT_D1=nom['d1_psnr'],nominal_GT_D2=nom['d2_psnr'],
                MINE_D1=r['d1_psnr'],MINE_D2=r['d2_psnr'],same_voxel_GT_measured=same is not None,
                quality_target_D1_met=r['d1_psnr']>=nom['d1_psnr'],quality_target_D2_met=r['d2_psnr']>=nom['d2_psnr'],
                rate_vs_nominal_GT_percent=100*(r['bits']/nom['bits']-1),
                same_setting_GT_bits=same['bits']if same else None,same_setting_GT_D1=same['d1_psnr']if same else None,
                same_setting_GT_D2=same['d2_psnr']if same else None,
                same_setting_C_percent=100*(r['bits']/same['bits']-1)if same else None,
                original9_reference=compare(r,anchors[gt]),fair_GT_envelope=compare(r,fair_anchor[gt],True),file=r['file'])
            for m in ('d1','d2'):
                row['equal_quality_'+m+'_percent']=row['fair_GT_envelope'][m].get('equal_quality_percent')
            rows.append(row)
        for gt in VALIDATION:
            for n in NOMINAL:
                nom=gt_measured[gt,n];options=[];base=[]
                for f in FACTORS:
                    r=measured[gt,n,f];g=gt_measured.get((gt,r['voxel_size']))
                    if g is None:continue
                    base.append(g);options.append(r)
                def best(candidates):
                    good=[r for r in candidates if r['d1_psnr']>=nom['d1_psnr']and r['d2_psnr']>=nom['d2_psnr']]
                    return min(good,key=lambda r:r['bits'])if good else None
                b,m=best(base),best(options)
                selections.append(dict(cloud=Path(gt).stem,nominal_voxel=n,GT_selected_voxel=b['voxel_size'],GT_bits=b['bits'],
                    MINE_selected_voxel=m['voxel_size']if m else None,MINE_bits=m['bits']if m else None,
                    target_rate_change_percent=100*(m['bits']/b['bits']-1)if m else None,
                    MINE_D1=m['d1_psnr']if m else None,MINE_D2=m['d2_psnr']if m else None,
                    target_D1=nom['d1_psnr'],target_D2=nom['d2_psnr'],
                    MINE_file=m['file']if m else None,
                    status='feasible'if m else 'No measured paired MINE meets BOTH exact quality targets'))
        original=[r for r in rows if r['multiplier']==1.]
        valid=[r for r in rows if r['same_voxel_GT_measured']and all(r['fair_GT_envelope'][m]['status']=='ok'for m in ('d1','d2'))]
        # This pilot never reports BD for three nominal targets. A positive
        # decision requires actual quality recovery AND an absolute RD benefit.
        feasible=all(s['MINE_bits']is not None for s in selections)
        target_gain=float(np.mean([s['target_rate_change_percent']for s in selections]))if feasible else None
        promising=[r for r in valid if r['multiplier']!=1. and all(r['equal_quality_'+m+'_percent']<0 for m in ('d1','d2'))]
        original_mean={m:float(np.mean([r['fair_GT_envelope'][m]['log_rate_delta']for r in original]))for m in ('d1','d2')}
        selected_mean=None
        if feasible:
            selected_rows=[next(r for r in rows if r['file']==s['MINE_file'])for s in selections]
            if all(r['fair_GT_envelope'][m]['status']=='ok'for r in selected_rows for m in ('d1','d2')):
                selected_mean={m:float(np.mean([r['fair_GT_envelope'][m]['log_rate_delta']for r in selected_rows]))for m in ('d1','d2')}
        advance=bool(feasible and target_gain<0 and promising and selected_mean is not None and
            all(selected_mean[m]<min(0.,original_mean[m])for m in ('d1','d2')))
        decision=dict(advance=advance,all_six_quality_targets_feasible=feasible,mean_target_rate_percent=target_gain,
            paired_candidates_better_than_GT_in_both_metrics=len(promising),BD_rate=None,
            reason='Clear preliminary benefit; additional GT pairing and fixed-Validation curve verification required'if advance else'No clear paired quality-target RD benefit; stop without expanding',
            new_actual_encodes=study.fresh['actual_encodes'],fresh_inferences=study.fresh['inferences'],cached_measurements=study.reused,
            same_setting_unpaired_conditions=sum(not r['same_voxel_GT_measured']for r in rows))
        decision.update(original_mean_log_RD=original_mean,selected_mean_log_RD=selected_mean)
        save_json(folder/'observations.json',rows);save_json(folder/'quality_target_selections.json',selections);save_json(folder/'decision.json',decision)
        save_json(folder/'raw_points.json',dict(GT=list(gt_measured.values()),MINE=list(measured.values()),original_MINE9=mine_old))
        w=openpyxl.Workbook();w.remove(w.active)
        def sheet(name,items):
            s=w.create_sheet(name);keys=list(dict.fromkeys(k for r in items for k in r));s.append(keys)
            for r in items:s.append([json.dumps(r.get(k),ensure_ascii=False)if isinstance(r.get(k),(dict,list,tuple))else r.get(k)for k in keys])
            s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
        sheet('Candidate comparisons',rows);sheet('Quality target selection',selections);sheet('Decision',[decision])
        sheet('Raw GT',list(gt_measured.values()));sheet('Raw MINE',list(measured.values()))
        w.save(folder/'results.xlsx')
        changed=[p for p,h in protect.items()if sha256(p)!=h]
        save_json(folder/'integrity.json',dict(protected_files=len(protect),changed=changed))
        if changed:raise RuntimeError('Protected file changed')
        print('DECISION',json.dumps(decision),flush=True)
    finally:study.close()
    write_report(folder)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--refine-parent',type=Path);p.add_argument('--report-parent',type=Path);a=p.parse_args()
    if a.report_parent:finish(a.report_parent);return
    if a.refine_parent:refine_midpoint(a.refine_parent);return
    folder=a.output or Path(tempfile.mkdtemp(prefix='20261130_quality_match_',dir='/data/maejima/log/independent_experiments'))/'pilot'
    print('OUTPUT',folder,flush=True);run(folder,a.resume)


if __name__=='__main__':main()
