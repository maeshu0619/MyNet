from pathlib import Path
import json,csv,hashlib,collections,re
p=Path(__file__).parent
# Preserve phase1 assets. Only phase2 artifacts are updated here.
with (p/'02_issue_matrix.csv').open() as f:rows=list(csv.DictReader(f))
for r in rows:
 if r['指摘番号']=='C3':r['副状態']='B/E'
 if r['指摘番号']=='No.78':r['最新実態と差分']='新規集計：現在Git追跡作業木は約35.55GiB（lstat、symlink先非加算、Git履歴サイズでない）。ゼロ長1550件、うちルートの引数名7件を確認。原17GBは旧版値。空stderr/ログや__init__を一括不要とは判断しない。'
 if r['指摘番号'] in ['No.61','No.62','No.63','No.64','No.65','No.66','No.67','No.68']:
  r['最新実態と差分']='原報告の対象語句を現版PDF '+r['現論文PDFページ']+'で検出。02の原文要約に沿って該当文/式/参照を修正する。コード変更・再訓練不要。'
 if r['指摘番号']=='No.71':
  r['現論文PDFページ']='図2.12/2.13のキャプション対応は再確認必要';r['副状態']='H';r['最新実態と差分']='現版の当該キャプションの同一性はテキスト差分だけでは最終確定できていない。旧番号をそのまま差替えず原図を確認してから題を分離する。'
with (p/'02_issue_matrix.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Known facts added after the main document build.
manifest=json.loads((p/'pdf_manifest.json').read_text())
para='\n## 原本の識別\n\n|資料|パス|ページ|SHA256|\n|---|---|---:|---|\n'
for d in manifest:
 pages=re.search(r'^Pages:\s*(\d+)',d['pdfinfo'],re.M).group(1)
 para+='|'+Path(d['file']).name+'|'+d['file']+'|'+pages+'|'+d['sha256']+'|\n'
f=p/'01_summary.md';f.write_text(f.read_text()+para+'\n旧78ページ論文のSHAは不明。同じ2026-12-25という日付だけでは版一致を保証できない。新たな公開木調査では約35.55GiBの追跡作業木と、ルートの空引数名ファイル7件を確認した（Gitオブジェクト履歴のサイズではない）。\n')
f=p/'04_code_corrections.md';s=f.read_text().replace('現在treeの17GB・空7件は未再集計。','追加のpublic_tree_inventory.jsonで現在追跡作業木約35.55GiB、ゼロ長1550件、ルートの空引数名7件を確認した。元報告の17GBを現在値としては使わない。空stderrやパッケージinitまで一括削除せず、公開用artifact除外とサーバ保管を分ける。');f.write_text(s)
f=p/'07_unresolved.md';s=f.read_text().replace('現在treeの17GB/空7件の正確な再集計、','Git履歴全体の容量監査、').replace('MyNet直下の公開再現ファイル不足は確認したが、','追跡作業木の容量とルート7空ファイルはpublic_tree_inventory.jsonで新規確認済み。MyNet直下の公開再現ファイル不足は確認したが、');f.write_text(s)
# A compact per-page search index is sufficient; extraction was performed once.
for name in ['thesis','review']:
 pages=(p/(name+'.txt')).read_text().split('\f')
 idx=[]
 for pg,s in enumerate(pages,1):
  if s.strip():idx.append(dict(pdf_page=pg,heading=' '.join(s.split())[:120]))
 (p/(name+'_page_index.json')).write_text(json.dumps(idx,ensure_ascii=False,indent=2))
before=json.loads((p/'protected_before.json').read_text());changed=[f for f,h in before.items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
assert not changed,changed
with (p/'02_issue_matrix.csv').open() as f:check=list(csv.DictReader(f))
assert len(check)==97 and len({r['指摘番号'] for r in check})==97
assert all(r['原文照合済み']=='yes' and r['教授原文抽出'] for r in check)
for name in ['01_summary.md','02_issue_matrix.csv','03_thesis_corrections.md','04_code_corrections.md','05_experiment_plan.md','06_design_decision.md','07_unresolved.md']:assert (p/name).stat().st_size>0
(p/'integrity_after.json').write_text(json.dumps(dict(existing_sources_and_phase1_changed=changed,issues=97,unique_issue_ids=97,report_files=7,gpu_training_or_evaluation_started=False),indent=2))
print('97 unique original items; seven reports; protected content unchanged')
