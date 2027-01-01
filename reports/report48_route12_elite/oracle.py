"""Finite measured training-pool oracle; no codec, old weights, or test access."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route12.bd_objective import measured,WIDTHS
from experiments.route9.fast_environment import digest
from utils.bdrate.io import read_vertices


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def search(base,pools,starts):
    cache={};invalid=0;trials=0
    def objective(ids):
        nonlocal invalid,trials
        key=tuple(ids)
        if key not in cache:
            trials+=1
            try:cache[key]=measured(base,[pools[i][j]['row']for i,j in enumerate(ids)])
            except ValueError as error:invalid+=1;cache[key]=dict(invalid=str(error))
        return cache[key]
    best=None
    for start in starts:
        ids=list(start);v=objective(ids)
        if 'invalid'in v:continue
        for sweep in range(5):
            changed=False
            for i in range(9):
                chosen=ids[i]
                for j in range(len(pools[i])):
                    candidate=list(ids);candidate[i]=j;x=objective(candidate)
                    if 'invalid'not in x and x['j_bd']<v['j_bd']-1e-12:
                        chosen=j;v=x
                if chosen!=ids[i]:ids[i]=chosen;changed=True
            if not changed:break
        if best is None or v['j_bd']<best['summary']['j_bd']:
            best=dict(summary={k:v[k]for k in ('d1','d2','j_bd','pchip')},indices=ids,
                      points=[pools[i][j]for i,j in enumerate(ids)])
    return dict(best=best,curve_combinations_tested=trials,invalid_combinations=invalid,
                method='multi-start coordinate descent on a finite measured pool; NOT exhaustive global optimum')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='append',type=Path,required=True)
    p.add_argument('--series',default='loot');p.add_argument('--include-proposals',action='store_true')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    pools=[[]for _ in WIDTHS];seen=[{}for _ in WIDTHS];starts=[];inputs={};rows_by_q=[{}for _ in WIDTHS]
    contract=None;quality=None;entry=None;proposal_ids=[];unresolved=[];index_audits=[]
    for root in a.run:
        # Resolve only this Run's emitted proposals against its declared physical
        # cache/reuse closure; do not recount earlier Runs as unresolved here.
        proposal_ids=[]
        init=read(root/'fresh_initialization.json')
        if init.get('initialization')!='fresh constructors; no pretrained preprocessing weights':raise ValueError('Only verified fresh runs are admitted')
        split=read(root/'split.json')
        if a.series not in split['train']:raise ValueError('Oracle restricted to declared TRAIN frames')
        current=split['train'][a.series]['entry']
        if entry is not None and current['source_sha256']!=entry['source_sha256']:raise ValueError('Mixed frame')
        entry=current
        guard=read(root/'runtime_guard.json')
        if contract is not None and contract!=guard['native_contract']:raise ValueError('Mixed Native contracts')
        contract=guard['native_contract']
        def insert(row,label):
            nonlocal quality
            if row.get('native_contract')!=contract:raise ValueError('Row Native contract differs')
            if quality is not None and quality!=row.get('quality_contract'):raise ValueError('Mixed metric contracts')
            quality=row.get('quality_contract');i=WIDTHS.index(float(row['voxel_size']))
            key=(row['bits'],row['d1_psnr'],row['d2_psnr'])
            if key not in seen[i]:
                seen[i][key]=len(pools[i]);pools[i].append(dict(row=row,source=label))
            return seen[i][key]
        files=sorted(root.glob('curve_*.json'))+sorted(root.glob('initial_training_*.json'))
        for path in files:
            data=read(path)
            if data['summary'].get('series')!=a.series or not data['summary'].get('valid'):continue
            inputs[str(path)]=sha(path)
            starts.append([insert(x['row'],str(path))for x in data['points']])
            if a.include_proposals:
                proposal_ids.extend((float(x['q']),c['id'],str(path))for x in data['points']for c in x['candidate_details'])
        # Used ONLY to find the exact unedited reference, never additional teachers.
        for path in (root/'actual_cache'/contract/entry['source_sha256']).rglob('row.json'):
            row=read(path)
            if 'd1_psnr'in row and row.get('quality_contract')==quality:
                i=WIDTHS.index(float(row['voxel_size']));rows_by_q[i][Path(row['grid']).parent.parent.name]=row
        if a.include_proposals:
            from reports.report48_route12_elite.measurement_index import build
            index,ia=build(root,a.series,quality);index_audits.append(ia)
            for q,identity,source in proposal_ids:
                value=index.get((q,identity))
                if value:
                    insert(value['row'],source+' / proposal '+identity);inputs[value['path']]=value['sha256']
                else:unresolved.append(dict(q=q,identity=identity,source=source))
    base=[]
    for i,q in enumerate(WIDTHS):
        grid=a.run[0]/'live_inputs'/entry['source_sha256']/str(q)/'grid.ply'
        original=read_vertices(grid)[0];key=digest(original)
        if key not in rows_by_q[i]:
            roots=list(a.run)
            for root in a.run:
                roots.extend(Path(x)for x in read(root/'submission.json').get('reuse_runs',[]))
            for root in roots:
                for path in (root/'actual_cache'/contract/entry['source_sha256']/str(q)/key).glob('*/row.json'):
                    row=read(path)
                    if 'd1_psnr'in row and row.get('quality_contract')==quality:
                        rows_by_q[i][key]=row;inputs[str(path)]=sha(path)
        if key not in rows_by_q[i]:raise ValueError('No measured exact unedited baseline q='+str(q))
        row=rows_by_q[i][key]
        if int(row['n0'])!=len(original):raise ValueError('Baseline point count differs')
        base.append(row)
    result=search(base,pools,starts)
    result.update(series=a.series,native_contract=contract,quality_contract=quality,pool_sizes=list(map(len,pools)),
        include_measured_proposals=a.include_proposals,index_audits=index_audits,unresolved_proposals=unresolved,
        input_sha256=inputs,new_actual=0,scope='Only final outputs and optionally actually emitted/measured legal proposals of verified fresh training runs. '
        'Nine q choices may come from different historical policies: this is an offline oracle, never an on-policy curve/gradient. '
        'Does not prove one shared Network can jointly represent this oracle, or bound unseen actions.')
    with a.output.open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(summary=result['best']['summary']if result['best']else None,pool_sizes=result['pool_sizes'],
        combinations=result['curve_combinations_tested'],invalid=result['invalid_combinations'],new_actual=0),indent=2))


if __name__=='__main__':main()
