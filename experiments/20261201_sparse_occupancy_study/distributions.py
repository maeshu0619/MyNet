"""Deterministic integer sets and explicitly charged Add/Prune edits."""
from itertools import product
import numpy as np

SIZE=128
POINTS=8192
BUDGET=64
FAMILIES=('plane','sphere','clusters','random_sparse','leaf_phase_control','coarse_sibling_control')
ANCHORS=set(product((0,SIZE-1),repeat=3))
OFFSETS=sorted((p for p in product((-1,0,1),repeat=3) if any(p)),key=lambda p:(sum(abs(v) for v in p),p))
SIX=[p for p in OFFSETS if sum(abs(v) for v in p)==1]


def rows(values):
    return np.asarray(sorted(set(map(tuple,values))),dtype=np.int64).reshape(-1,3)


def controlled_random(seed):
    rng=np.random.RandomState(10000+seed)
    blocked={tuple(np.array(p)//8) for p in ANCHORS}
    cells=np.array([p for p in product(range(SIZE//4),repeat=3) if tuple(np.array(p)//2) not in blocked],dtype=np.int64)
    cells=cells[rng.choice(len(cells),POINTS-8,replace=False)]
    phase=rng.randint(0,4,size=cells.shape)
    return cells,phase


def generate(family,seed):
    rng=np.random.RandomState(2000+seed)
    if family=='plane':
        candidates=np.array([[x,y,64] for x in range(1,127) for y in range(1,127)],dtype=np.int64)
    elif family=='sphere':
        a=np.stack(np.meshgrid(np.arange(18,111),np.arange(18,111),np.arange(18,111),indexing='ij'),-1).reshape(-1,3)
        distance=np.linalg.norm(a-63.5,axis=1)
        candidates=a[np.abs(distance-44.)<=.65]
    elif family=='clusters':
        candidates=np.array([np.array(p)+corner for corner in product((12,100),repeat=3)
                             for p in product(range(12),repeat=3)],dtype=np.int64)
    else:
        cells,phase=controlled_random(seed)
        if family=='leaf_phase_control':phase=np.zeros_like(phase)
        elif family=='coarse_sibling_control':cells=cells.copy();cells[:,0]^=1
        elif family!='random_sparse':raise ValueError(family)
        result=rows(list(map(tuple,cells*4+phase))+list(ANCHORS))
        assert len(result)==POINTS
        return result
    result=rows(list(map(tuple,candidates[rng.choice(len(candidates),POINTS-8,replace=False)]))+list(ANCHORS))
    assert len(result)==POINTS and np.array_equal(result.min(0),[0,0,0]) and np.array_equal(result.max(0),[127,127,127])
    return result


def pools(points,level):
    result={}
    for p in map(tuple,points):result.setdefault(tuple(np.array(p)//(2**level)),[]).append(p)
    return result


def degree6(cell,occupied):
    return sum(tuple(np.array(cell)+d) in occupied for d in SIX)


RULES={
    'plane':('sibling_swap','prune_coded_cells'),
    'sphere':('add_fine','add_coded_cells'),
    'clusters':('prune_fine','prune_coded_cells'),
    'random_sparse':('sibling_swap','prune_isolated'),
    'leaf_phase_control':('coarse_sibling_swap','create_isolation'),
    'coarse_sibling_control':('prune_isolated','reduce_isolation'),
}


def edit(points,rule,seed,budget=BUDGET):
    rng=np.random.RandomState(71000+seed)
    original=set(map(tuple,points));occupied=set(original);removed=[];added=[]
    fine=pools(points,1);coded=pools(points,2)
    def remove(p):occupied.remove(p);removed.append(p)
    def add(p):occupied.add(p);added.append(p)
    def legal(p):return all(0<=v<SIZE for v in p) and p not in occupied
    shuffled=[tuple(points[i]) for i in rng.permutation(len(points)) if tuple(points[i]) not in ANCHORS]
    if rule=='sibling_swap':
        used=set()
        for p in shuffled:
            key=tuple(np.array(p)//2)
            if key in used:continue
            options=[tuple(np.array(key)*2+d) for d in product((0,1),repeat=3)]
            options=[q for q in options if legal(q) and q not in original]
            if not options:continue
            remove(p);add(options[int(rng.randint(len(options)))]);used.add(key)
            if len(removed)*2>=budget:break
    elif rule in ('prune_fine','prune_isolated','prune_coded_cells'):
        if rule=='prune_fine':
            counts={key:len(v) for key,v in fine.items()}
            for p in shuffled:
                key=tuple(np.array(p)//2)
                if counts[key]>1:remove(p);counts[key]-=1
                if len(removed)>=budget:break
        elif rule=='prune_isolated':
            cells=set(coded)
            candidates=[p for p in shuffled if len(coded[tuple(np.array(p)//4)])==1 and degree6(tuple(np.array(p)//4),cells)==0]
            for p in candidates[:budget]:remove(p)
        else:
            # Prefer complete coded cells; exact residual is explicit partial
            # pruning, never falsely counted as an additional removed cell.
            groups=[v for v in coded.values() if not ANCHORS.intersection(v)]
            groups.sort(key=lambda v:(-len(v),v[0]))
            for group in groups:
                if len(removed)+len(group)<=budget:
                    for p in group:remove(p)
                if len(removed)==budget:break
            for p in shuffled:
                if len(removed)==budget:break
                if p in occupied:remove(p)
    elif rule in ('add_fine','add_coded_cells'):
        parents=set(fine);cells=set(coded)
        for p in shuffled:
            for d in OFFSETS:
                q=tuple(np.array(p)+d)
                if not legal(q) or q in original:continue
                key1=tuple(np.array(q)//2);key2=tuple(np.array(q)//4)
                if rule=='add_fine' and key1 not in parents:continue
                if rule=='add_coded_cells' and key2 in cells:continue
                add(q);cells.add(key2)
                if len(added)==budget:break
            if len(added)==budget:break
    elif rule in ('coarse_sibling_swap','create_isolation','reduce_isolation'):
        cells=set(coded)
        for p in shuffled:
            source=tuple(np.array(p)//4)
            if p not in occupied or len(coded[source])!=1:continue
            degree=degree6(source,cells)
            if rule=='create_isolation' and degree==0:continue
            if rule=='reduce_isolation' and degree!=0:continue
            for d in OFFSETS:
                q=tuple(np.array(p)+d);target=tuple(np.array(q)//4)
                if not legal(q) or q in original or target in cells or target==source:continue
                if rule=='coarse_sibling_swap' and tuple(np.array(source)//2)!=tuple(np.array(target)//2):continue
                after=cells-{source}
                target_degree=degree6(target,after)
                if rule=='create_isolation' and target_degree!=0:continue
                if rule=='reduce_isolation' and target_degree==0:continue
                remove(p);add(q);cells.remove(source);cells.add(target)
                break
            if len(removed)*2>=budget:break
    else:raise ValueError(rule)
    result=rows(occupied)
    assert set(removed)<=original and not set(added)&original
    assert len(set(removed))==len(removed) and len(set(added))==len(added)
    assert ANCHORS<=occupied and np.array_equal(result.min(0),[0,0,0]) and np.array_equal(result.max(0),[127,127,127])
    assert len(removed)+len(added)<=budget
    assert occupied==(original-set(removed))|set(added)
    return result,dict(rule=rule,Prune=len(removed),Add=len(added),Adjust=0,
                       charged_operations=len(removed)+len(added),requested_budget=budget,
                       remove_coords=removed,add_coords=added,integer_set_operations_only=True)


def validate():
    summary=[]
    for seed in (0,1):
        random=generate('random_sparse',seed)
        for family in FAMILIES:
            x=generate(family,seed)
            if family in ('leaf_phase_control','coarse_sibling_control'):
                assert all(len(rows(x//2**level))==len(rows(random//2**level)) for level in range(8))
                if family=='leaf_phase_control':assert np.array_equal(rows(x//4),rows(random//4))
            for rule in RULES[family]:
                y,audit=edit(x,rule,seed)
                assert audit['charged_operations']==BUDGET,(family,seed,rule,audit['charged_operations'])
                if rule in ('sibling_swap','add_fine','prune_fine'):
                    assert np.array_equal(rows(x//2),rows(y//2))
                if rule in ('coarse_sibling_swap','create_isolation','reduce_isolation'):
                    assert len(x)==len(y) and len(rows(x//4))==len(rows(y//4))
                if rule=='coarse_sibling_swap':assert np.array_equal(rows(x//8),rows(y//8))
                summary.append((family,seed,rule,audit['Prune'],audit['Add']))
    return summary


if __name__=='__main__':
    for r in validate():print(*r)
