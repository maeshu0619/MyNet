"""全Actual完了後の最終報告。既存ファイルは読み取りだけ、出力先は新規。"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from utils.bdrate.io import save_json


def load(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--actual',type=Path,required=True);p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--structure',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    complete=load(a.actual/'completed.json');a.output.mkdir(parents=True,exist_ok=False)
    means=pd.read_csv(a.analysis/'averages.csv');rd=pd.read_csv(a.analysis/'RD_points.csv');bd=pd.read_csv(a.analysis/'BD.csv')
    oracle=pd.read_csv(a.analysis/'Oracle.csv');structure=pd.read_csv(a.structure/'structure.csv');events=pd.read_csv(a.structure/'events.csv')
    structural_summary=load(a.structure/'summary.json')
    # 既存18更新の再集計だけ。新しいbackward/optimizerは実行しない。
    old=ROOT/'experiments/route6/run04';training=[json.loads(l)for l in (old/'steps.jsonl').read_text().splitlines()];grad=[]
    for step in training:
        for name,values in step['learning']['clip_roles']['autonomous_gradient_groups'].items():
            grad.append(dict(step=step['step'],role=name,**values,update_relative=step['learning']['update_relative']))
    gradients=pd.DataFrame(grad);gradient_summary=gradients.groupby('role').agg(raw_L2_mean=('before','mean'),after_L2_mean=('after','mean'),
        clipped_fraction=('before',lambda x:float((x>1.).mean())))
    null=load(a.actual/'null_adjust_undo/completed.json');nullrows=[]
    for row in null['cases']:
        nullrows.append(dict(cloud=row['source'],removed_Adjust=row['proof']['pairs'],
            X2_N0_N1_unchanged=row['proof']['structure']['codec_representation_unchanged'],
            old_bits=row['original_plan']['bits'],new_bits=row['Actual']['bits'],main_stream_identical=row['main_stream_identical'],
            decoded_set_equal=row['decoded_set_equal'],old_CD=row['original_input_geometry']['CD'],new_CD=row['input_geometry']['CD'],
            old_D1=row['original_plan']['d1_psnr'],new_D1=row['MINE_quality']['d1_psnr'],
            old_D2=row['original_plan']['d2_psnr'],new_D2=row['MINE_quality']['d2_psnr']))
    nullframe=pd.DataFrame(nullrows)
    event_summary=events.groupby('operation').agg(events=('index','count'),immediate_invariant=('immediate_invariant','sum'),
        inverse_legal=('final_inverse_legal','sum'),final_invariant=('leave_one_out_invariant','sum'))
    event_summary['final_invariant_fraction']=event_summary.final_invariant/event_summary.inverse_legal
    target_summary=oracle[oracle.criterion.isin(['joint_standard','D1_only_standard','D2_only_standard'])].groupby(['interpolation','criterion'])[['D1_standard','D2_standard']].mean()
    target=target_summary.loc[('akima','joint_standard')]
    tests=means[(means.split=='test')&(means.interpolation=='akima')].pivot(index='method',columns='metric',values='bd_rate_percent')
    val=means[(means.split=='validation')&(means.interpolation=='akima')].pivot(index='method',columns='metric',values='bd_rate_percent')
    candidates=rd[(rd.split=='validation')&(rd.method!='NoEdit')].copy()
    candidates['both_matched_better']=(candidates.d1_pchip_rate_percent<0)&(candidates.d2_pchip_rate_percent<0)
    candidate_summary=candidates.groupby(['method','voxel_size']).agg(points=('bits','count'),both_good=('both_matched_better','sum'),
        D1_matched_mean=('d1_pchip_rate_percent','mean'),D2_matched_mean=('d2_pchip_rate_percent','mean'))
    hypotheses=[
        dict(hypothesis='A',judgement='方式レベルで支持、内部候補poolの到達性は未証明',evidence='固定Prune100が同条件Route6よりRD良好。Network単独が同一Prune集合を選べる確率/内部候補包含は未計測。'),
        dict(hypothesis='B',judgement='今回の有限4方式集合で強く支持',evidence='各Val4^9全組合せで、各metric単独最良も約-1%。D1/D2-5%を満たす組合せなし。全合法Voxel編集の不可能性は証明していない。'),
        dict(hypothesis='C',judgement='旧Adjustでは支持、現在Route6の主因という証拠なし',evidence='2実対照でstream/復号同一なのにCD変化。現Route6訓練18/Test36の完成Planは全てX2と実復号集合が変化。既存18更新で幾何項によるJ符号反転0。'),
        dict(hypothesis='D',judgement='有限候補内で支持',evidence='Valの共同OracleはPrune主体だがv4は両frameで無編集、v2.5はframe/補間方式で選択が異なる。真の全行動最適性ではない。'),
        dict(hypothesis='E',judgement='Fine clipの強い拘束は確認、停滞の主因は未確定',evidence='Fine Amount18/18clip、パラメータ更新は非ゼロ。異なるframe/条件/重みのnorm履歴だけで真の方策勾配分散やclipの因果効果とはしない。')]
    pd.DataFrame(hypotheses).to_csv(a.output/'hypotheses.csv',index=False)
    for name,frame in [('matched_candidate_regions',candidate_summary.reset_index()),('gradient_history',gradients),
        ('event_summary',event_summary.reset_index()),('null_controls',nullframe),('oracle_bounds',target_summary.reset_index())]:
        frame.to_csv(a.output/(name+'.csv'),index=False)
    with pd.ExcelWriter(a.output/'results.xlsx',engine='openpyxl')as writer:
        for name,frame in [('Same condition BD',means),('Per cloud BD',bd),('Actual RD points',rd),('Validation Oracle',oracle),
            ('Candidate regions',candidate_summary.reset_index()),('X2 N0 N1 audit',structure),('Event audit',events),
            ('Null controls',nullframe),('Gradient history',gradients),('Hypotheses',pd.DataFrame(hypotheses))]:
            frame.to_excel(writer,sheet_name=name,index=False)
    source_refs=[
        ('../compress/octree/SparsePCGC/test/coder.py','LossyCoderDense.downscale',354),
        ('../compress/octree/SparsePCGC/test/coder.py','LossyCoderDense.upscale',373),
        ('utils/bdrate/learned_worker.py','sparsepcgc: side保存/decoded X2からのupscale',138),
        ('models/route6/learning.py','objective / Learner.update',10),
        ('experiments/route4_frozen_rd/common.py','compose',25),
        ('experiments/route6_diagnosis/oracle.py','enumerate_oracle',35),
        ('experiments/route6_diagnosis/audit_saved.py','events',18)]
    save_json(a.output/'summary.json',dict(Test_Akima=tests.to_dict('index'),Validation_Akima=val.to_dict('index'),
        Oracle_joint_standard_Akima=target.to_dict(),hypotheses=hypotheses,
        fresh_prune_encodes=complete['fresh_encodes'],fresh_null_encodes=null['new_encodes'],new_training=False,
        next_one_design='Native復号入力タプル(ordered X2,N0,N1)を単位とするSR品質付き局所RDOの実現可能性検証。新NN/長期訓練は行わない。'))
    text=f'''Route6 最終切り分け・固定方式比較監査（2026-12-04）
==================================================
結論
同条件Prune100はRoute6より良いRDを示したが、既存4方式の理想選択でも-5%は確認できなかった。
次の開発は一案だけ：Native復号入力タプル(ordered X2,N0,N1)を編集単位とした、SR品質付き局所RDOの実現可能性検証。
現在の候補のselector追加や、学習率/幾何係数の調整、根拠のない長期訓練は優先しない。
今回のコード追加は独立実験だけ。Route1～6/Native Codec/既存checkpoint/logは変更しない。

1. 同一条件の比較
Testは既存Route6と同じ1343/1292/1742/0828、v=1/1.25/1.5/1.75/2/2.25/2.5/3/4。
今回は既に露出したTestの固定方式比較監査。新しい未知Testや汎化検証とは呼ばない。
AE0/SR2、CPU8thread、同じNative重み、MPEG 0.13.4、peak1023、GT KNN16+MST法線。
main+sideの物理総bits。AE0のSLNE0、既存wrapper584bit。両bpp分母はOriginal GT点数。
Test Akima（4frame算術平均、全9点）:
{tests.to_string()}
Validation Akima（2frame、全9点）:
{val.to_string()}
Akima/PCHIP別・frame別・積分範囲・警告・全RD点はExcel/CSV参照。
別frameにおける過去のPrune約-1%を今回のTest数値に流用していない。
Prune100は凍結42.pthの元Networkで全操作Planを生成し、元の優先順位/合法依存を保つcomposeでPruneのみ抽出。
量を再配分したり、Add/Adjustを切って別Prune Whereを再推論したりする方式ではない。
Validation18点の全操作出力は既存CPU対照の座標集合と完全一致。元クラスを使い、legacy_route=False。
全54Prune測定後に元NNの全state Tensorが不変であることも確認した。新規訓練/optimizer更新なし。

2. Nativeへ反映される構造
AE0/SR2ではX0からpooling2回でX2=floor(X0/4)。保存countsはN0=|X0|,N1=|floor(X0/2)|。
lossless streamはX2を表し、SRは実復号したordered X2と保存N1/N0から復元する。
N2の増減が0でもX2セル交換なら集合は違う。N2だけで同値判定しない。
また、X2不変でも単一Add/PruneはN0を変えるのでdecoder不可視と決めつけない。
集合/保存点数が同じという論理同値候補と、実装上の座標順序を含む実復号の一致は区別する。
全Planの構造・実復号集合監査:
{json.dumps(structural_summary,ensure_ascii=False,indent=2)}
X0_togglesは最終集合対称差の実Voxel数。Adjustイベント数と混同しない。
retained_X2内の編集もN0/N1へ影響しうるため、表の割合を「全て無駄」とは解釈しない。
旧全操作のイベント監査（即時状態と、完成Planから1操作を戻す反実仮想を区別）:
{event_summary.to_string()}
反実仮想が合法な操作だけを分母にする。将来依存で逆操作できない場合はNone/未判定。
旧Adjustには最終Plan内で同値のものが多いが、Route6は既にAdjustを無効化している。

3. 復号不可視編集と幾何損失
全操作Planから同値Adjust32個を取り消す対照をValidation2frameでActual測定した。
座標は既存Planのものだけ。逆操作を合法Add/Pruneへ展開し、新しい位置の性能探索はしていない。
X2/N0/N1を保つことだけで対照を選び、bits/PSNRで有利な対を選んでいない。
{nullframe.to_string(index=False)}
両方とも物理main/sideと復号点集合・D1/D2が同じなのに、Original GT対編集CDは変化した。
したがって入力幾何損失の順位は最終復号品質の順位と一致しない場合がある。
ただし既存Route6の訓練18Planは全てX2と実復号集合が変わり、入力幾何項を除いてもJ符号反転は0件。
この対照だけから現在の停滞の主因をCと結論しない。構造同値群の存在と学習阻害の因果を分ける。
最初の同X1 Add/Prune対抽出は既存訓練Plan内に候補がなく、Actual前に停止した。失敗ログを残した。
以後は既存全操作のleave-one-out同値Adjustを使い、対照2件だけを実測した。未実行値を成果と数えない。

4. 既存候補のRD可能性
同条件ValidationでNoEdit/Prune100/Route6微調整後/凍結42全操作の4方式を比較。
den6は別方式。過去監査でAE0/SR2実測22行はloot1000で、今回Val1151/1100とは異なる。
同じframe/物理stream/Codec条件のden6保存曲線を確認できないため混ぜない。新den6探索は行わない。
各候補のD1/D2 PSNRに対応するGT log10(bits)曲線をAkima/PCHIPで補間。
支持範囲外はN/A、外挿/PSNR同値許容幅/追加丸めは使わない。
同品質レート差[%]=100*(B_candidate/B_GT(q_candidate)-1)。D1/D2を別々に記録する。
{candidate_summary.to_string()}
端点のN/Aを「悪化」や「無編集が最適」と決めつけない。以下の全9点曲線で別に確認する。

5. 有限Oracleの全列挙
4方式×9層、1frameにつき4^9=262144通り、2frameで524288通りを全列挙した。
各曲線は各vから1つずつ必ず9点を使用。rate/D1/D2非単調なら組合せ全体をinvalidとし、点を消さない。
今回の組合せは全て単調だった。全組合せのbest値はSciPy由来のbatch cubic積分で計算し、選定曲線を既存bd_rateで再照合。
曲線ごとの標準共通範囲と、全候補に共通する事前算出固定範囲を両方記録した。Akima/PCHIP別に列挙。
各frameでD1/D2の悪い方を最小にした曲線の標準Akima平均: D1 {target['D1_standard']:.9f}%, D2 {target['D2_standard']:.9f}%。
metric単独を理想選択した場合も含む平均:
{target_summary.to_string()}
metric単独最小のframe平均が-5%へ届かないため、この有限集合のどの組合せにも平均D1/D2同時-5%の根拠はない。
これは計測した4方式の有限集合の結論。全候補poolの全部分集合/全合法Voxel編集/将来の学習結果の不可能性ではない。
各frame最小maxを選んだ平均を、frame間tradeoffも含むdataset全体の厳密minimax最適値とは呼ばない。
無編集を選んだvでも9点は残る。不利なRD点の削除ではなく、明示的な候補選択である。
例えば共同最良はPrune主体だがv4は両frameで無編集。v2.5はframe/補間によりNoEdit/Prune/Route6が異なる。
OracleはValidation上の診断値。学習済みNetwork単独の性能、実装したEncoder RDO、Testの成果として報告しない。
Testにはこの選択規則を持ち込まず、既定Prune100の比較だけを行った。

6. 仮説A～E
{pd.DataFrame(hypotheses).to_string(index=False)}
旧18更新の役割別勾配再集計:
{gradient_summary.to_string()}
Fineは18/18 clipだが、元の報告どおり39Tensorが更新し、固定重み/bufferは不変だった。
ここでのstep間norm分布はframe/条件/重みが異なる。固定条件で反復した方策勾配分散の実測ではない。
clip無しの対照訓練は実施していないため、clipを原因と断定したり、上限を上げれば改善すると主張しない。

7. 次に実装する変更は一案
「Native復号入力タプル(ordered X2,N0,N1)の同値類を編集単位にするSR品質付き局所RDO」。
現在の4候補のselectorを高度化してもOracle上限の差は小さく、-5%狙いの優先順位は低い。
既存Rate改善Planを出発点に、隣接少数X2のoccupancy交換/追加削除と、実現可能なN0/N1を一体で提案する。
同じNative復号入力へ写るX0微小配置は一つの同値類として扱い、無意味なWhereの違いで探索を増やさない。
各タプルを合法X0 Add/Pruneへ実現し、実X0編集数を課金。保存点数を架空に書換える方式ではない。
良否はNative再計算の総bitsとOriginal GT対SR復号D1/D2の両方で判定する。Node数/固定GT CDFをgainとしない。
同一ordered X2/同一モデル/同一top-kの検証済み条件だけSR直接評価を再利用し、変化したX2で必要なActualを省略しない。
これはRoute5で既に失敗した「X2 BundleをNNで選ぶ」方式の再提案ではない。Decoder入力同値類の縮約と、実SR品質での選別が変更点。
N0だけ±16/64やGT countsへ戻す補正は過去Route5で回復が小さかったため、それだけを新案として繰り返さない。
最初は訓練/Validationの少数タプルでRD改善余地を確認する。改善がなければ新Network/長期訓練へ進まない。
現在の結果はこの新単位で-5%を達成できる証明でもない。検証すべき次の一点として絞った。
今回のコードはその新RDO/新Networkを実装せず、比較監査・切り分けだけで終了する。

8. 再現・費用・保護
新規ActualはPrune {complete['fresh_encodes']}件 + 同値対照 {null['new_encodes']}件。GTは既存同条件を再利用。
NNは凍結一個、Nativeはresident worker。共有GPUが使用中のためCPU8threadで計測し、既存processは停止しない。
新規単体検査8件（整数構造/同値/文脈依存/積分/既知Oracle/外挿拒否）の合格と、実18点Forward再現を確認した。
Source/Codec/重み/旧report/logの保護hashと旧成果物listingを開始時に記録。最終保護結果はprotection.json参照。
新規追加: experiments/route6_diagnosis/配下だけ。既存Routeやargsを編集しない。
再現:
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 /home/maejima/miniconda3/envs/myOA/bin/python -B experiments/route6_diagnosis/run.py --output /data/maejima/log/independent_experiments/NEW_DIRECTORY
python -B experiments/route6_diagnosis/audit_saved.py --actual /ACTUAL_ROOT --output /NEW_STRUCTURE_ROOT
python -B experiments/route6_diagnosis/analyze.py --actual /ACTUAL_ROOT --output /NEW_ANALYSIS_ROOT
python -B experiments/route6_diagnosis/null_control.py --actual /ACTUAL_ROOT --output /NEW_NULL_ROOT
今回の保存場所: {a.actual.resolve()}
保護記録とstdout/stderr: experiments/route6_diagnosis/20261204_013046_8bac72/
引用コード（現行ファイルを読み取り）:
{pd.DataFrame(source_refs,columns=['file','function','line']).to_string(index=False)}
'''
    (a.output/'REPORT.txt').write_text(text)
    print(tests.to_string());print('Oracle',target.to_dict())


if __name__=='__main__':main()
