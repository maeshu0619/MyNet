"""Export measured RD tables and recompute strict BD without Codec/GPU/training.

Baseline rows are found by the ORIGINAL integer-grid digest, source/Codec/quality
contracts and exact q. No point is inferred from a plotted curve or a BD scalar.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route9.fast_environment import digest
from experiments.route12.bd_objective import measured,WIDTHS
from experiments.route9_count_joint.collect import signature
from utils.bdrate.io import read_vertices

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--baseline-run',type=Path)
    parser.add_argument('--prefix',default='evaluation')
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args(argv)
    if a.output.exists():parser.error('Use a new output directory; existing data is never overwritten')
    base_root=a.baseline_run or a.run_root
    protocol=json.loads((base_root/'protected/protocol.json').read_text())
    records={r['entry']['id']:r for rows in protocol.values() if isinstance(rows,list) for r in rows if isinstance(r,dict) and 'entry' in r}
    split=json.loads((base_root/'split.json').read_text())
    records.update({alias:record for group in split.values() for alias,record in group.items()})
    files=sorted(a.run_root.glob(a.prefix+'_*.json'))
    if not files:parser.error('No completed point files for the given prefix')
    table=[];metrics=[];snapshots=[]
    for file in files:
        value=json.loads(file.read_text());points=value['points'];summary=value['summary']
        if tuple(p['q'] for p in points)!=WIDTHS:raise ValueError('Incomplete or reordered physical curve: '+str(file))
        name=summary['series'];record=records[name.split('/')[-1]];entry=record['entry']
        baseline=[];selected=[];receipts=[]
        for point in points:
            q=point['q'];row=point['row'];contract=row['native_contract'];quality=row['quality_contract']
            grid=base_root/'live_inputs'/entry['source_sha256']/str(q)/'grid.ply'
            xyz=read_vertices(grid)[0];point_hash=digest(xyz)
            path=base_root/'actual_cache'/contract/entry['source_sha256']/str(q)/point_hash/quality/'row.json'
            if not path.is_file():
                # Same immutable geometry/GT/Codec/metric namespace used by the
                # actual runner. This is a lookup, never a synthesized RD point.
                from experiments.route9.fast_environment import GLOBAL
                shared=GLOBAL/contract/entry['source_sha256']/str(q)/point_hash/quality/'row.json'
                if not shared.is_file():raise FileNotFoundError('Measured original baseline unavailable in run/shared cache: '+str(path))
                path=shared
            reference=json.loads(path.read_text())
            if digest(read_vertices(reference['grid'])[0])!=point_hash:raise ValueError('Original baseline geometry mismatch')
            if reference['bits']!=point['baseline_bits'] or reference['native_contract']!=contract or reference['quality_contract']!=quality:
                raise ValueError('Baseline contract/physical-bit mismatch')
            for label,r in [('native',reference),('selected',row)]:
                signature(r)  # N0/N1, voxel width and physical side header.
                streams=[Path(s) for s in r['actual']['streams']]
                sizes=[8*s.stat().st_size for s in streams]
                if sum(sizes)!=r['bits']:raise ValueError('Physical stream byte sum mismatch')
                if r['n0']!=len(read_vertices(r['grid'])[0]):raise ValueError('Stream/input count metadata mismatch')
                table.append(dict(series=name,q=q,method=label,bits=r['bits'],main_bits=sizes[0],side_bits=sum(sizes[1:]),
                    bpp_original_gt=r['bits']/entry['points'],original_gt_points=entry['points'],
                    d1_psnr=r['d1_psnr'],d2_psnr=r['d2_psnr'],n0=r['n0'],n1=r['n1'],
                    native_contract=contract,quality_contract=quality,source_sha256=entry['source_sha256']))
                receipts.append(dict(q=q,method=label,grid=r['grid'],grid_sha256=hashlib.sha256(Path(r['grid']).read_bytes()).hexdigest(),
                    stream_sha256=[hashlib.sha256(s.read_bytes()).hexdigest() for s in streams],
                    decoded_sha256=hashlib.sha256(Path(r['actual']['decoded_path']).read_bytes()).hexdigest()))
            baseline.append(dict(reference,voxel_size=q));selected.append(dict(row,voxel_size=q))
        result=measured(baseline,selected)
        if any(abs(result[k]-summary[k])>1e-10 for k in ('d1','d2','j_bd')):raise ValueError('Recomputed BD differs from saved measurement')
        metrics.append(dict(series=name,**result))
        snapshots.append(dict(series=name,baseline=baseline,selected=selected,physical_receipts=receipts))
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/'rd_points.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,list(table[0]));writer.writeheader();writer.writerows(table)
    (a.output/'bd_results.json').write_text(json.dumps(metrics,indent=2))
    (a.output/'measured_rows.json').write_text(json.dumps(snapshots,indent=2))
    (a.output/'manifest.json').write_text(json.dumps(dict(input_root=str(a.run_root),baseline_root=str(base_root),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        curves=len(metrics),points=len(table),recomputed_equal=True,scope='Read-only physical-row export, no fresh Actual; backend contracts retained'),indent=2))
    print('EXPORTED',len(metrics),'curves',len(table),'rows; strict BD exactly reproduced')

if __name__=='__main__':main()
