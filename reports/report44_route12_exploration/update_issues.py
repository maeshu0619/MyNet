"""Carry every professor item forward with evidence, never bulk-close paper/rights."""
import csv,json,collections,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1]
LEARNING={'C3','C4','No.1','No.2','No.3','No.4'}
EVALUATION={'No.11','No.12','No.13','No.14','No.16','No.18','No.22','No.80'}
UNKNOWN={'C1','C2','C5','No.20'}
EXTERNAL={f'No.{i}' for i in range(72,80)}|{'C11'}
AUTHOR={'C15','C16','C17'}
def main():
    with (REPO/'reports/report43_route12_full/02_issue_plan.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==97 and len({r['指摘番号'] for r in rows})==97
    proof=OUT/'submission_verification.json';verified=proof.exists() and json.loads(proof.read_text()).get('all_pass',False) and 'inference' in json.loads(proof.read_text())
    for r in rows:
        i=r['指摘番号'];r['Report44変更前']=r['Report43対応状況'];status='3'
        r['Report44コード判定']='論文対応が中心・アルゴリズム変更不要'
        r['Report44対応内容']='Report43/phase2の個別原文照合を継承。現行Report44と論文を一致させる。'
        r['Report44検証証拠']='Report44.md; Report43/phase2の該当指摘行（原文/PDF頁/現68頁版対応を保持）'
        r['Report44残存課題']=r['Report43残存課題']
        r['Report44論文反映']=r['対象ファイル章節']
        if i in LEARNING:
            status='2';r['Report44コード判定']='共同BD学習実装済み、CPU短期の両軸改善あり'
            r['Report44対応内容']='508102要素のfull共同学習を維持。9点BD-PG/RB、KL、Scorer .15 Huber/.04 ranking、3 AdamW/WD0/module clip1を実態通り記録。補助由来勾配の独立監査を追加。'
            r['Report44検証証拠']='eight_invariants.json; comparison8.json; e26開発8 D1=-3.543678085/D2=-4.439478779; formal_runtime.py/install; Module_updates.csv; '+('submission_verification.json' if verified else '最新版保存再開・監査の統合検証中')
            r['Report44残存課題']='新規hybrid適格性、複数seed、長期性能は未証明。16曲線は8曲線を上回らない。論文の旧PG/half/Route8由来の記述は本文修正が必要。'
        elif i in EVALUATION:
            status='2';r['Report44コード判定']='入力/保存/再集計/可視化経路を実装、実験の不足を分離'
            r['Report44対応内容']='全9点bits/side/bpp/PSNR・strict Akima/PCHIP再計算を保存。greedy開発4、固定対照、3探索率、幅独立診断。任意PLY入口は既存pure inferenceを使用。'
            r['Report44検証証拠']='development_effects.json; comparison8.json; export_rd_e26_8_r43baseline.log; formal.py; formal_monitor.py; submission_verification.json（完了分のみ）'
            r['Report44残存課題']='全9系列の新規正式hybrid、片段学習/基本のみ等の完全アブレーション、未知実形状の汎化、複数seedは未完。CPUをhybridの代替証拠としない。'
        elif i in UNKNOWN:
            status='6';r['Report44コード判定']='不足原資料・祖先履歴はコードで復元不能'
            r['Report44残存課題']='旧78頁版/図4.4原画像と、42/Root等の完全な祖先学習履歴の不足。新しいRunのmanifest・Checkpoint・図CSVは対応付けたが、過去の出所を推測で確定しない。'
        elif i in EXTERNAL:
            status='4';r['Report44コード判定']='提出入口・資料・ソースbundleを追加、外部再現性の未達あり'
            r['Report44対応内容']='formal.pyの日付ログ/再開/評価/infer、SUBMISSION_README、環境version JSON、DEPENDENCIES、source-only export。旧コード/実験cache/Checkpointは削除しない。'
            r['Report44検証証拠']='formal_tests.log; formal_help.txt; export_submission.py; SUBMISSION_README.md; DEPENDENCIES.md; submission_environment_*.json'
            r['Report44残存課題']='全資産の絶対パス可搬化、別環境構築、公開反映、第三者重み/データの配布許諾は未完。No.74はログ/入出力の設定可能化まで。公開/PUSH/履歴改変は未実施。'
        elif i in AUTHOR:
            status='5';r['Report44コード判定']='著者・所属機関の手続きが必要'
            r['Report44残存課題']='表紙/概要、生成AI利用申告、大学の正式な類似度検査はコード実装で完了にしない。'
        elif i in {'No.69','No.70'}:
            status='1';r['Report44コード判定']='既存原本照合で解決済み判定を維持';r['Report44検証証拠']='phase2/02_issue_matrix.csvの個別原文照合・現68頁版; Report43対応状況を継承'
        r['Report44対応状況']=status
        r['Report44完了条件']='対応コード/元CSV/該当論文記述を確認し、必要な正式評価・外部確認・著者作業を完了する。'+r['解決確認条件']
    with (OUT/'02_issue_plan.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    counts=collections.Counter(r['Report44対応状況'] for r in rows)
    (OUT/'issue_counts.json').write_text(json.dumps(dict(total=len(rows),counts=counts,
        categories={'1':'完全解決','2':'コード/設計実装・追加実験/本文整合が必要','3':'論文本文修正が必要','4':'外部依存/権利/第三者再現性','5':'未解決・著者手続き','6':'証拠不足'},latest_integration_verified=verified),indent=2))
    provenance=[]
    for v in json.loads((REPO/'reports/report43_route12_full/pdf_provenance.json').read_text()):
        p=Path(v['file']);current=hashlib.sha256(p.read_bytes()).hexdigest();provenance.append(dict(file=str(p),sha256=current,unchanged_since_report43=current==v['sha256']))
    (OUT/'review_provenance.json').write_text(json.dumps(provenance,indent=2))
    assert all(p['unchanged_since_report43'] for p in provenance),'PDF changed: original extraction cannot be reused uncritically'
    print(dict(counts))
if __name__=='__main__':main()
