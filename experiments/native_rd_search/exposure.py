"""性能を参照せず、記録に露出のないframeを事前選択する限定的な監査。"""
import argparse
from datetime import datetime,timezone,timedelta
import json
import os
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,sha256


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    names=re.compile(rb'(?:longdress|loot|redandblack|soldier)_vox10_\d{4}')
    seen=set();hits={};scanned=0;skipped=0
    # 巨大な生点群やCodec中間Tensorを走査せず、実験記録・評価manifestを対象とする。
    roots=[ROOT/'experiments',ROOT/'reports',Path('/data/maejima/log/independent_experiments')]
    roots+=list(Path('/data/maejima/log').glob('2026*/MyNetwork_test_BDrate'))
    excluded={'source_snapshot','source_after','source_before','source_delivery','source_final','final_source',
        'shared_cache','shared_native','codec','native_worker','worker','frames','__pycache__',
        'outputs','streams','cache','inference','candidate_cache'}
    suffixes={'.json','.jsonl','.txt','.md','.csv','.log','.stdout','.stderr'}
    for root in roots:
        for current,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in excluded and not d.startswith('native_rd_search')]
            for file in files:
                p=Path(current)/file
                if p.suffix not in suffixes:continue
                try:
                    size=p.stat().st_size
                    if size>4*1024**2:skipped+=1;continue
                    found={n.decode()for n in names.findall(p.read_bytes())};scanned+=1
                    for name in found:seen.add(name);hits.setdefault(name,[]).append(str(p))
                except OSError:continue
    manifest=Path('/data/maejima/log/20261104/MyNetwork_train/SparsePCGC/174041_training_frames.json')
    train=json.loads(manifest.read_text());training={Path(p).stem for s in train['sequences']for p in s['files']};seen|=training
    data=Path('/data/maejima/data/ground/8i');selected=[]
    for sequence in ('longdress','loot','redandblack','soldier'):
        available=sorted((data/sequence).glob('*.ply'))
        # 後ろ43番目から順に監査し、品質値を一度も読むことなく最初の未露出frameを選ぶ。
        candidates=available[-43::-1]+available[-42:]
        source=next(p for p in candidates if p.stem not in seen)
        selected.append(dict(source=str(source),source_sha256=sha256(source),previous_hits=[],
            source42_training_overlap=source.stem in training))
    save_json(out/'audit.json',dict(created_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        frames=selected,scanned_small_records=scanned,skipped_large_records=skipped,roots=roots,
        selection_rule='各系列の後ろ43番目から逆順に、既存小規模記録に名前がなくsource42訓練と非重複の最初のframe。品質未参照。',
        source42_manifest_sha256=sha256(manifest),
        limitations='全ての過去利用歴/Native codec事前学習の非露出を証明しない。同じ4系列内の未使用frameであり未知系列ではない。',
        known_exposed_count=len(seen)))
    print(json.dumps(selected),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
