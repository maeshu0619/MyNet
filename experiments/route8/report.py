"""全RD点・失敗・学習指標を保存する。評価値は加工しない。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
from experiments.route8.data import registry
from experiments.route8.protect import verify as protect
from experiments.route8.decoder import verify as decoder
from experiments.route8.rd import matched
from utils.bdrate.io import save_json,sha256
from experiments.native_rd_search.pilot import header

def independent(base,mine,m,method,stored):
    if stored['status']!='ok':return dict(status=stored['status'],error=stored.get('error'))
    def interpolate(rows):
        x=np.asarray([r[m+'_psnr'] for r in rows]);y=np.log10([r['bits'] for r in rows]);order=np.argsort(x)
        return {'akima':Akima1DInterpolator,'pchip':PchipInterpolator}[method](x[order],y[order])
    a,b=interpolate(base),interpolate(mine);lo,hi=stored['psnr_low'],stored['psnr_high']
    value=100*np.expm1(np.log(10)*quad(lambda x:float(b(x)-a(x)),lo,hi,epsabs=1e-10,points=sorted(set([float(v) for v in np.r_[a.x,b.x] if lo<v<hi])))[0]/(hi-lo))
    if abs(value-stored['bd_rate_percent'])>1e-5:raise RuntimeError('独立BD積分が不一致')
    return dict(value_percent=value,absolute_error=abs(value-stored['bd_rate_percent']),low=lo,high=hi)

def report(root):
    root=Path(root);out=root/'final_report';out.mkdir(exist_ok=True)
    protection=protect(root);decoding=decoder(root) if(root/'evaluations/test_core').exists() else []
    # 再開前の完了測定も含めて集計する。cache参照と新規測定を混同しない。
    native_calls=[];mpeg_calls=[]
    for p in (root/'frames').glob('**/result.json'):
        try:d=json.loads(p.read_text())
        except (OSError,json.JSONDecodeError):continue
        if 'native_weight_sha256' not in d:continue
        request=p.parent/'request.json';command=json.loads(request.read_text()).get('command') if request.exists() else 'GT_codec'
        native_calls.append(dict(path=str(p),command=command,encodes=d.get('encode_count',0),
            seconds=d.get('seconds'),SR_calls=d.get('SR_calls'),CPU_peak_MiB=d.get('process_lifetime_peak_CPU_MiB')))
    for p in (root/'frames').glob('**/pc_error.status.json'):
        try:d=json.loads(p.read_text())
        except (OSError,json.JSONDecodeError):continue
        mpeg_calls.append(dict(path=str(p),returncode=d.get('returncode'),seconds=d.get('elapsed_seconds')))
    pd.DataFrame(native_calls).to_csv(out/'native_calls_all_resumes.csv',index=False)
    pd.DataFrame(mpeg_calls).to_csv(out/'mpeg_calls_all_resumes.csv',index=False)
    manifest=json.loads((root/'manifest.json').read_text());rd=[];bd=[];checks=[];costs=[];timing=[]
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for p in sorted((root/'evaluations').glob('*/*/completed.json')):
        d=json.loads(p.read_text());scope=p.parent.parent.name;e=d['entry'];base=d['baseline']
        timing.append(dict(scope=scope,cloud=e['id'],dataset=e['dataset'],seconds=d['seconds'],new_encode_calls=d['additional_encode_calls']))
        for name,rows in d['methods'].items():
            for r,b in zip(rows,base):
                actual=r['actual'];total=8*sum(Path(p).stat().st_size for p in actual['streams'])
                if total!=r['bits'] or not np.isclose(r['bpp'],r['bits']/e['points'],rtol=1e-12):raise RuntimeError('物理総bits/bpp分母が不一致')
                row=dict(scope=scope,dataset=e['dataset'],cloud=e['id'],method=name,voxel=r['voxel_size'],bits=total,bpp=r['bpp'],
                    main_bits=8*Path(actual['streams'][0]).stat().st_size,side_bits=8*Path(actual['streams'][1]).stat().st_size,
                    Actual_compression_percent=100*(r['bits']/b['bits']-1),d1_psnr=r['d1_psnr'],d2_psnr=r['d2_psnr'],
                    d1_delta=r['d1_psnr']-b['d1_psnr'],d2_delta=r['d2_psnr']-b['d2_psnr'])
                n0,n1=header(actual['streams'][1])['counts'];gt0,gt1=header(b['actual']['streams'][1])['counts']
                row.update(N0=n0,N1=n1,N0_ratio_to_GT=n0/gt0,N1_ratio_to_GT=n1/gt1,
                    count_correction_Add=r.get('operations',{}).get('Add'),count_correction_Prune=r.get('operations',{}).get('Prune'),
                    legal_repair_used=r.get('operations',{}).get('legal_repair_used',False))
                for m in ('d1','d2'):row[m+'_matched_rate_percent']=matched(base,r,m,'pchip')['rate_percent']
                rd.append(row)
            for m,methods in d['BD'][name].items():
                for method,values in methods.items():
                    bd.append(dict(values,scope=scope,dataset=e['dataset'],cloud=e['id'],method=name,metric=m,interpolator=method))
                    check=independent(base,rows,m,method,values);checks.append(dict(scope=scope,cloud=e['id'],method=name,metric=m,interpolator=method,**check))
        if scope.startswith('test'):
            fig,axs=plt.subplots(1,2,figsize=(11,4))
            for j,m in enumerate(('d1','d2')):
                for name,rows in d['methods'].items():
                    axs[j].plot([r['bpp'] for r in rows],[r[m+'_psnr'] for r in rows],'.-',label=name)
                axs[j].set(xlabel='bits / Original GT point',ylabel=m.upper()+' PSNR [dB]');axs[j].legend(fontsize=6)
            fig.suptitle(scope+' '+e['id']);fig.tight_layout();fig.savefig(out/(scope+'_'+e['id']+'.png'));plt.close(fig)
    rdf=pd.DataFrame(rd);bdf=pd.DataFrame(bd);times=pd.DataFrame(timing)
    summary=[]
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        for r in json.loads(p.read_text()):summary.append(dict(scope=p.parent.name,**r))
    summary=pd.DataFrame(summary)
    for name,frame in [('RD_points',rdf),('BD_frames',bdf),('BD_datasets',summary),('Timings',times),('BD_independent',pd.DataFrame(checks))]:frame.to_csv(out/(name+'.csv'),index=False)
    ranks=[];training=[]
    for p in sorted((root/'training').glob('*/validation_ranks.csv')):
        f=pd.read_csv(p);f['run']=p.parent.name;ranks.append(f)
    for p in sorted((root/'training').glob('*/history.csv')):
        f=pd.read_csv(p);f['run']=p.parent.name;training.append(f)
        fig,axs=plt.subplots(1,3,figsize=(12,3));axs[0].plot(f.epoch,f.loss);axs[0].set_title('Supervised loss (not BD)')
        axs[1].plot(f.epoch,f.screen_worst_balanced);axs[1].set_title('Native SR/reference-bit screen [%]')
        axs[2].plot(f.epoch,f.clip_rate);axs[2].set_title('Gradient clip fraction');fig.tight_layout();fig.savefig(out/(p.parent.name+'_learning.png'));plt.close(fig)
    rks=pd.concat(ranks,ignore_index=True) if ranks else pd.DataFrame();hist=pd.concat(training,ignore_index=True) if training else pd.DataFrame()
    if(root/'frozen.json').exists():
        from experiments.route8.train import restore,entries
        from experiments.route8.data import TeacherDataset,rank_metrics
        import torch
        model,checkpoint=restore(root/'best_policy.pth');torch.set_num_threads(2)
        rows=list(TeacherDataset(entries(root,checkpoint['candidate_mode'],{'test_8i','test_mixed_object','test_zeroshot_and_adapt'})))
        with torch.no_grad():predictions=[model.metric_scores(r['context'],r['actions'],r['extra'])[0].numpy() for r in rows]
        if rows:
            f=pd.DataFrame(rank_metrics(predictions,rows));f['run']='posthoc_Test_no_retraining';rks=pd.concat([rks,f],ignore_index=True)
    improvement=json.loads((root/'improvement_audit.json').read_text())['records'] if(root/'improvement_audit.json').exists() else []
    count_diagnostic=json.loads((root/'count_space_validation.json').read_text()) if(root/'count_space_validation.json').exists() else None
    boundary=json.loads((root/'boundary_validation_repaired.json').read_text()) if(root/'boundary_validation_repaired.json').exists() else None
    split=pd.DataFrame([r['entry'] for r in registry(root)])
    with pd.ExcelWriter(out/'results.xlsx') as w:
        for name,frame in [('RD_points',rdf),('BD_per_frame',bdf),('BD_per_dataset',summary),('Timings',times),('Rank_metrics',rks),('Training',hist),('Split',split),('Independent_integral',pd.DataFrame(checks)),('Decoder',pd.DataFrame(decoding)),('Stage2_Actual',pd.DataFrame(improvement))]:
            frame.to_excel(w,sheet_name=name,index=False)
    selected=json.loads((root/'selection.json').read_text()) if(root/'selection.json').exists() else None
    test=summary[(summary.scope=='test_core')&(summary.interpolator=='akima')] if len(summary) else summary
    target=test[(test.dataset=='8i')&(test.method=='Route8_Network')] if len(test) else test
    achieved=len(target)==2 and target.BD_percent.notna().all() and (target.BD_percent<=-5).all() and (target.strict_legacy_status=='ok').all()
    text='Route8 実測最終報告\n==================\n'
    text+='Network単独の8i独立9点 D1/D2とも−5%: '+('達成' if achieved else '未達または未測定')+'\n'
    text+='\n方式: 凍結42.pth Prune100 → Native ordered X2/count/classifier → Route7初期重み + 小規模D1/D2/密度条件層 → 合法整数X0 → Actual Native stream\n'
    text+='計6,961パラメータ、元Route7 6,241。joint_klは未使用の成分Head96個を固定し6,865個を学習。新規大型Encoder/Criticなし。Network入力にMPEG品質なし。\n'
    text+='候補: coarse35 + NoEdit、unifiedは凍結Route7を中心とする最大4 fine。訓練/Validation/推論が同じ規則。\n'
    text+='教師学習: 成分別KL/Huberを対照とし、joint_klではmax(D1,D2同品質レート差)の単一scoreを学ぶ。保存教師はon-policy勾配に流用しない。\n'
    text+='joint_kl: t_j=softmax(-max_m Delta_jm / 0.75), L=KL(t || softmax(s))。GT支持範囲外は外挿せず、合法性と支持範囲を区別する。\n'
    text+='成分別目的のD1悪化を受け、共同目的と訓練データのみの12次元特徴標準化を独立比較した。採用はActual Valのみ。\n'
    text+='joint_klのD1/D2別順位/MAEは単一worst scoreとの診断であり、独立した二成分回帰器の予測精度とは呼ばない。追加標準化は24個のbuffer統計で、学習パラメータは増やしていない。\n'
    text+='\n採用設定: '+str(selected['name'] if selected else None)+'\n'
    text+='\n同条件独立Test (Akima; データセット間で平均しない):\n'+test.to_string(index=False)+'\n'
    if len(summary):
        extra_tests=summary[summary.scope.isin(['test_8i_only','test_adapt'])&(summary.interpolator=='akima')]
        text+='\n8i-only学習およびUVG追加学習の独立比較:\n'+extra_tests.to_string(index=False)+'\n'
    text+='\nA=8iのみ学習、B=8i+MVUB学習候補/UVG zero-shot、C=UVG追加学習。Cをzero-shotと呼ばない。\n'
    text+='Aは採用Bと同じ候補/目的/構成/標準化手順で8iラベルだけを使う対照。旧8i成分KLの結果は別の比較実験として残す。\n'
    text+='最終採用重みの実際の学習ドメイン: '+str(selected.get('selected_training_domain') if selected else None)+'。学習改良が不採用なら元Route7性能をRoute8の獲得性能と主張しない。\n'
    text+='8iは同一4系列のframe holdout。MVUBはsarah subject holdout。UVGはsequence holdoutだが人物同一性は未確認。\n'
    text+='露出監査は小規模manifest/報告に限定。全過去履歴やNative事前学習との非重複を保証しない。\n'
    text+='\n座標/測定: Original GT基準。8i peak1023、MVUB/UVG peak511。法線はGT KNN16+MST、公式CTC法線ではない。\n'
    text+='9量子化点の係数1/1.25/1.5/1.75/2/2.25/2.5/3/4 × 訓練で固定した近傍間隔。今回の各Datasetで中央値は1。\n'
    text+='UVG zero-shotのRD scaleは未ラベルUVG座標の事前校正を使用し、UVG品質ラベルでBを学習/選定しない。\n'
    text+='MYSP0001 side73byteを含む物理bits。bpp分母Original GT。Akima主/PCHIP補助、外挿・PSNR丸め・不利点除外なし。\n'
    text+='外部9点のrate非単調はstrict legacy invalidを保持し、全knotsをそのまま積分したraw診断値を併記する。strict-valid BDと混同しない。式/点/評価値の補正なし。\n'
    text+='\n限界: CountのみではPruneと主streamは原則同じ。−5%が可能という保証はなく、Teacher超えはActual BDのみで判定する。\n'
    text+='学習対象は保存N0/N1の共同順位であり、42.pthのPrune位置は凍結。合法X0実現で追加されるAdd/Pruneは別途記録し、元Pruneだけの微小編集数と混同しない。\n'
    text+='Route8のみ、旧realizerが失敗したN1増加に対しbbox内の合法親を先に抽出する補完を追加。旧成功例/Route7比較/初期再現は維持し、補完使用はRD_pointsのlegal_repair_usedへ記録。\n'
    if count_diagnostic:
        text+='\n有限Count空間の診断（Native SR + Prune参照bits、Actual最終性能や数学的上限ではない）:\n'
        for c in count_diagnostic['cases']:
            text+=c['entry']['dataset']+'/'+c['entry']['sequence']+': '+str({m:d['BD']['akima'].get('bd_rate_percent') for m,d in c['separate_metric_optimism'].items()})+'\n'
        text+='D1/D2それぞれ別の最良Planを使った楽観診断。両指標を同時に達成した性能ではない。8iのD1はこの有限集合でも約−3.7〜−3.8%で、Count模倣だけで−5%を保証できない。\n'
    if boundary:
        success=sum(r.get('improves_both_Actual_BD',False) for c in boundary['cases'] for r in c['rows'])
        text+='v2上限側の追加候補を合法化してActual再確認: 両BD改善 '+str(success)+'/'+str(sum(len(c['rows']) for c in boundary['cases']))+'。改善しない候補範囲拡大は採用しない。\n'
    text+='既存native_rd_search/REPORT.txtの第2/3巡ではX2編集、Add/Prune+count、N1下限0.65/0.75が既に不採用。今回それらの失敗実験は再実行しなかった。\n'
    text+='MVUB/UVGは既存localデータ。取得日不明。MVUB Microsoft配布、UVG TAU配布の非商用研究用条件を参照。新規ダウンロードなし。\n'
    text+='MVUB source: https://plenodb.jpeg.org/pc/microsoft/\nUVG source/license: https://tie-ultravideo.rd.tuni.fi/UVG-VPC/index.html / UVG-VPC_LICENSE_AGREEMENT.pdf\n'
    text+='\n再現: python -B train.py --test_route 8 --run-root '+str(root)+' --stage status\n'
    text+='推論: python -B experiments/route8/infer.py --checkpoint '+str(root/'best_policy.pth')+' --input UNKNOWN.ply --voxel-size 2 --peak 1023 --output NEW_OUTPUT\n'
    text+='\n詳細: results.xlsx / RD_points.csv / BD_per_dataset.csv / Rank指標・学習曲線・保護監査・decoder_verification。\n'
    text+='全再開を通した新規物理encode完了数: '+str(sum(r['encodes'] for r in native_calls))+'。Native/MPEG個別時間は専用CSVに保存（process間の和、cold推論時間ではない）。\n'
    (out/'REPORT.txt').write_text(text)
    # Test前の凍結hashに一致するソースだけを保存し、結果と対応する実装を残す。
    if(root/'frozen.json').exists():
        import shutil
        frozen=json.loads((root/'frozen.json').read_text());snapshot=root/'source_snapshot'
        for name,h in frozen['sha256'].items():
            p=Path(name)
            if p.suffix!='.py':continue
            source=p
            if sha256(p)!=h:
                # 測定後の集計列名修正だけを監査付きで許可し、凍結時ソースも残す。
                journal=root/'report_formatting_fix.json'
                original=root/'source_frozen_before_report_fix'/p
                repair=json.loads(journal.read_text()) if journal.exists() else {}
                if (name!='experiments/route8/report.py' or not original.exists()
                    or sha256(original)!=h or repair.get('new_sha256')!=sha256(p)
                    or repair.get('old_sha256')!=h):
                    raise RuntimeError('凍結後にソースが変化: '+name)
                source=original
                shutil.copy2(p,root/'source_report_corrected.py')
            destination=snapshot/p;destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():shutil.copy2(source,destination)
    if not(out/'conclusion.json').exists():save_json(out/'conclusion.json',dict(network_8i_both_minus5=bool(achieved),selection=selected,protection=protection,decoder=decoding))
    print(text,flush=True)
