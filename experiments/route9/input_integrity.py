"""固定GTの座標照合だけを、双方の内容hashに結び付けて再利用する。"""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from utils.bdrate.io import read_vertices,sha256

CACHE=Path('/data/maejima/log/independent_experiments/route9_input_integrity')


def verify(source,gt,expected_sha,folder=CACHE):
    source,gt=Path(source),Path(gt);folder=Path(folder)
    a,b=sha256(source),sha256(gt)
    if a!=expected_sha:raise ValueError('元GTの内容hashが宣言と不一致')
    key=hashlib.sha256((a+':'+b).encode()).hexdigest();path=folder/(key+'.json')
    if path.exists():
        proof=json.loads(path.read_text())
        if proof['source_sha256']!=a or proof['gt_sha256']!=b or proof['coordinates_and_order_exact'] is not True:
            raise ValueError('GT照合cacheが不正')
        return
    if not np.array_equal(read_vertices(gt)[0],read_vertices(source)[0]):
        raise ValueError('保存済みGTが元sourceの座標/順序と不一致')
    if sha256(source)!=a or sha256(gt)!=b:raise ValueError('GT照合中に入力が変更された')
    folder.mkdir(parents=True,exist_ok=True);tmp=folder/(key+'.'+str(time.time_ns())+'.tmp')
    tmp.write_text(json.dumps(dict(source_sha256=a,gt_sha256=b,coordinates_and_order_exact=True)))
    tmp.replace(path)
