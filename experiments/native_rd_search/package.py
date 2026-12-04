"""最終9点の選択済み物理streamを複製して検算し、Decoder用manifestを作る。"""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load,header
from utils.bdrate.io import save_json,sha256


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);manifest=[]
    for root in a.roots:
        result=load(root/'final_completed.json')
        if result['split']!='test':raise ValueError('Test用manifestへValidationを混ぜない')
        for case in result['cases']:
            cloud=Path(case['source']).stem
            if len(case['mine'])!=9:raise ValueError('全9点が未完了')
            for b,row in zip(case['baseline'],case['mine']):
                v=row['voxel_size'];f=a.output/'streams'/cloud/str(v);f.mkdir(parents=True)
                actual=row['actual'];streams=[]
                for source in map(Path,actual['streams']):
                    dest=f/source.name;shutil.copy2(source,dest)
                    if sha256(source)!=sha256(dest):raise RuntimeError('stream複製不一致')
                    streams.append(str(dest.resolve()))
                bits=8*sum(Path(p).stat().st_size for p in streams)
                if bits!=row['bits']:raise RuntimeError('配布streamの総bits不一致')
                decoded=f/'decoded.ply';shutil.copy2(actual['decoded_path'],decoded)
                native_parent=Path(actual['streams'][0]).parent.parent
                input_path=next((native_parent/n for n in ('MINE_grid.ply','codec_grid.ply','grid.ply')if(native_parent/n).exists()),None)
                if input_path is not None:shutil.copy2(input_path,f/'encoder_input_grid.ply')
                h=header(streams[1]);record=dict(source=case['source'],cloud=cloud,voxel_size=v,AE=0,SR=2,
                    bits=bits,bpp=row['bpp'],Original_points=int(round(b['bits']/b['bpp'])),
                    C_percent=100*(bits/b['bits']-1),d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],
                    streams=streams,main_sha256=sha256(streams[0]),side_sha256=sha256(streams[1]),header=h,
                    expected_decoded=str(decoded.resolve()),decoded_file_sha256=sha256(decoded),
                    extra_candidate_ID_bits=0,decoder_requires_GT=False,decoder_requires_42=False,
                    original_measurement_root=str(root.resolve()),selection_role='Validationで固定したCurve_RDO主方式')
                save_json(f/'selection.json',record);manifest.append(record)
    if len(manifest)!=36 or len({r['cloud']for r in manifest})!=4:raise ValueError('4frame x9点が未完了')
    shutil.copy2(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json',a.output/'frozen_rule_iofixed.json')
    snapshot=a.output/'source_snapshot/experiments/native_rd_search';snapshot.mkdir(parents=True)
    for p in(ROOT/'experiments/native_rd_search').iterdir():
        if p.is_file():shutil.copy2(p,snapshot/p.name)
    save_json(a.output/'manifest.json',dict(records=manifest,points=36,frames=4,
        GT_used_only_at_encoder=True,source42_used_only_at_encoder=True,main_side_physical_bits=True))
    (a.output/'DECODER.txt').write_text('Native main + MYSP0001 side + fixed Native weights only.\n'
        'GT/42.pth/Plan/Replay/selection ID are not required by the decoder.\n'
        'Use experiments/native_rd_search/decode.py --main <occupancy.bin> --side <geometry.side.bin> --output <new directory>\n')
    print('Packaged',len(manifest),'actual streams; all copied bytes verified',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
