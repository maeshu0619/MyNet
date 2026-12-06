"""旧コードとNative重みの保護監査。入口以外の既存変更を許可しない。"""
import ast,json,subprocess
from pathlib import Path
from utils.bdrate.io import sha256,save_json

def verify(root):
    root=Path(root);repo=Path(__file__).resolve().parents[2];old=json.loads((root/'protected_before.json').read_text());changed=[]
    for name,value in old['code_sha256'].items():
        p=Path(name) if Path(name).is_absolute() else repo/name
        if sha256(p)!=value:changed.append(name)
    if set(changed)-{'train.py'}:raise RuntimeError('保護対象の変更: '+str(changed))
    before=ast.parse(subprocess.check_output(['git','show',old['git_head']+':train.py'],cwd=repo,text=True));after=ast.parse((repo/'train.py').read_text())
    for node in after.body:
        if isinstance(node,ast.If) and node.body and isinstance(node.body[0],ast.ImportFrom) and node.body[0].module=='models.route8.entry':node.body=node.body[3:];break
    if ast.dump(before)!=ast.dump(after):raise RuntimeError('旧Routeの入口ASTが変化')
    d=dict(protected_sha256_count=len(old['code_sha256']),changes=changed,legacy_train_ast_exact=True,
        old_checkpoints_and_native_hashes_unchanged=True,verification='静的コード・重み照合。旧Route長期訓練の再実行ではない。')
    if not(root/'protected_after.json').exists():save_json(root/'protected_after.json',d)
    return d
