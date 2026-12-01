"""Small predeclared diagnostic interventions; no policy update or rate ranking."""
import numpy as np


def sample_profile(menu,support,budget,profile,seed=917):
    """Exact X0-charge quotas. All choices uniform inside legal strata.

    favourable_mix: 1/8 Add from empty-X2 p>.5, remaining Prune from p<.5
    X2 bundles plus individual voxels. SR_control: 1/16 fine Add, remaining
    leaf/X1 Prune, dynamically preserving the complete original X2 set.
    These interventions are diagnostic Oracle support restrictions, not Actor.
    """
    kinds=np.array([3 if not len(r)else int(l)for r,l in zip(menu.removes,menu.levels)])
    native=menu.descriptors[:,14].numpy();new_coded=menu.descriptors[:,7].numpy()>0
    available=np.ones(len(kinds),dtype=bool);selected=[];removed=np.zeros(len(support['counts2']),dtype=np.int64)
    if profile=='favourable_mix':
        add_charge=budget//8;allowed_add=(kinds==3)&new_coded&(native>.5)
        allowed_prune=(kinds==0)|((kinds==2)&(native>=0)&(native<.5))
    elif profile=='SR_control':
        add_charge=budget//16;allowed_add=(kinds==3)&~new_coded
        allowed_prune=(kinds<2)
    else:raise ValueError(profile)
    cell=support['p2'][menu.anchors]
    # Independent RNGs keep Add/Prune draws reproducible across budgets.
    for phase,charge,mask in [('Add',add_charge,allowed_add),('Prune',budget-add_charge,allowed_prune)]:
        rng=np.random.RandomState(seed+(0 if phase=='Add'else 10000));remaining=charge
        while remaining:
            legal=available & mask & (menu.costs<=remaining)
            if phase=='Prune'and profile=='SR_control':
                legal &= removed[cell]+menu.costs<support['counts2'][cell]
            ids=np.flatnonzero(legal)
            if not len(ids):raise ValueError('Insufficient exact-budget profile support: '+profile+'/'+phase)
            chosen=int(rng.choice(ids));selected.append(chosen);remaining-=int(menu.costs[chosen]);available[chosen]=False
            rows=menu.removes[chosen]
            if len(rows):
                removed[cell[chosen]]+=len(rows)
                for row in rows:
                    available[menu.prune_incidence.get(int(row),[])]=False
                    available[menu.add_incidence.get(int(row),[])]=False
            else:
                anchor=int(menu.anchors[chosen]);available[menu.prune_incidence.get(anchor,[])]=False
                available[menu.add_incidence.get(anchor,[])]=False
    return dict(selected=selected,requested_budget=budget,realized_charge=budget,exhausted=False,menu_candidates=len(kinds))
