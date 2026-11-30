"""Bounded Actual local edit replacement with frozen Route4 weights.

Only new independent artifacts are written. Local geometry/occupancy proxies
generate candidates; all adoption decisions use actual decoded D1 AND D2 RD.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.route4_group_rd import GroupStudy, NINE, scores
from experiments.route4_quality_match import Pilot, ARCHIVE
from experiments.route4_frozen_rd.runner import Study, initial, VALIDATION, rowhash
from experiments.route4_frozen_rd.common import grid, compose
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import read_vertices, save_json, sha256, json_safe

PREVIOUS = Path('/data/maejima/log/independent_experiments/20261201_group_rd_eb36fjq9/study')
SIZES = [1., 2., 3.]
PROFILES = ['add_sibling', 'add_context', 'adjust_original', 'adjust_reverse',
            'adjust_orthogonal', 'adjust_geometry', 'prune_sibling',
            'prune_neighbor', 'coupled_relocation']
DIRS = [np.array([x,y,z],dtype=np.int64) for x in (-1,0,1) for y in (-1,0,1)
        for z in (-1,0,1) if (x,y,z)!=(0,0,0)]


def family(name):
    return 'prune' if name.startswith('coupled') else name.split('_')[0]


def edit(op, remove=(), add=(), tag=''):
    return dict(operation=op, remove_coords=[list(map(int,p)) for p in remove],
                add_coords=[list(map(int,p)) for p in add], candidate_id='local:'+tag)


class Generator:
    """Finite one-voxel/sibling neighborhood, never an all-voxel search."""
    def __init__(self, study, gt, voxel):
        started = time.perf_counter()
        self.v = voxel
        self.plan = study.plan(gt,voxel)
        base, self.plan, self.groups = study.partition(gt,voxel)
        self.base = base
        disabled = set(self.groups['Add.right']+self.groups['Adjust.all'])
        self.keep = [i for i in range(len(self.plan['candidates'])) if i not in disabled]
        baseline, audit = compose(base,[self.plan['candidates'][i] for i in self.keep])
        assert not audit['dependency_rejections']
        self.occupied = set(map(tuple,baseline.tolist()))
        self.base_lookup = {tuple(p):i for i,p in enumerate(base.tolist())}
        self.low, self.high = base.min(0), base.max(0)
        self.raw = study.xyz(gt)
        self.rawtree = cKDTree(self.raw)
        _, normals = read_vertices(study.normals(gt))
        self.normals = np.column_stack([normals[k] for k in ('nx','ny','nz')])
        self.cost_cache = {}
        # Marginal deletion proxy on the UNEDITED grid. This is not decoded D2.
        d, ix = cKDTree(base*voxel).query(self.raw,k=2,workers=2)
        e0 = self.raw-base[ix[:,0]]*voxel
        e1 = self.raw-base[ix[:,1]]*voxel
        plane0 = np.sum(e0*self.normals,axis=1)**2
        plane1 = np.sum(e1*self.normals,axis=1)**2
        self.delete_plane = np.bincount(ix[:,0],weights=np.maximum(plane1-plane0,0),minlength=len(base))
        self.delete_d1 = np.bincount(ix[:,0],weights=d[:,1]**2-d[:,0]**2,minlength=len(base))
        parent, inv = np.unique(base//2,axis=0,return_inverse=True)
        child = base%2
        bit = 1 << (child[:,0]*4+child[:,1]*2+child[:,2])
        masks = np.zeros(len(parent),dtype=np.int64)
        np.bitwise_or.at(masks,inv,bit)
        self.hist = np.bincount(masks,minlength=256)
        self.original_prunes = {tuple(self.plan['candidates'][i]['remove_coords'][0]) for i in self.groups['Prune.all']}
        self.generation_seconds = time.perf_counter()-started

    def legal_target(self, p, occupied):
        return bool(np.all(p>=self.low) and np.all(p<=self.high) and tuple(p) not in occupied)

    def cost(self, p):
        key = tuple(map(int,p))
        if key not in self.cost_cache:
            d, i = self.rawtree.query(np.array(p)*self.v)
            plane = float(np.dot(np.array(p)*self.v-self.raw[i],self.normals[i]))**2
            self.cost_cache[key] = (plane,float(d*d))
        return self.cost_cache[key]

    def pattern_cost(self, remove, add, occupied):
        """Empirical parent-mask prior used ONLY for proposing, not Actual bits."""
        affected = {tuple(np.array(p)//2) for p in list(remove)+list(add)}
        r, a = set(map(tuple,remove)),set(map(tuple,add))
        delta = 0.
        for parent in affected:
            before = after = 0
            for x in (0,1):
                for y in (0,1):
                    for z in (0,1):
                        p = tuple(2*np.array(parent)+[x,y,z]);bit=1<<(4*x+2*y+z)
                        if p in occupied:before |= bit
                        if (p in occupied and p not in r) or p in a:after |= bit
            delta -= math.log((self.hist[after]+1)/(self.hist[before]+1))
        return delta

    def deletion(self,p):
        i = self.base_lookup[tuple(p)]
        return (float(self.delete_plane[i]),float(self.delete_d1[i]))

    def siblings(self,p):
        parent = np.array(p)//2*2
        return [parent+[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)]

    def generate(self, profile):
        occupied = set(self.occupied)
        replacements = {}; extra = []; attempted = changed = 0
        provenance = []
        if profile.startswith('add_'):
            for i in self.groups['Add.right']:
                old = np.array(self.plan['candidates'][i]['add_coords'][0])
                choices = self.siblings(old) if profile=='add_sibling' else [old+d for d in DIRS]
                # Add executes BEFORE Prune: a voxel deleted later is not an
                # empty Add target at the time of insertion.
                choices = [p for p in choices if not np.array_equal(p,old)
                           and tuple(p) not in self.base_lookup and self.legal_target(p,occupied)]
                # Do not worsen the two local target geometry proxies relative
                # to the disabled original Add. Actual decoded RD remains free.
                c = self.cost(old)
                choices = [p for p in choices if all(a<=b+1e-10 for a,b in zip(self.cost(p),c))]
                attempted += 1
                if not choices:continue
                key = (lambda p:(*self.cost(p),self.pattern_cost([], [p],occupied),tuple(p))) if profile=='add_sibling' else (
                    lambda p:(self.pattern_cost([], [p],occupied),*self.cost(p),tuple(p)))
                p = min(choices,key=key)
                extra.append(edit('Add',add=[p],tag=f'{profile}:{i}'));occupied.add(tuple(p));changed += 1
                provenance.append(dict(original_index=i,original=old.tolist(),new=p.tolist()))
        elif profile.startswith('adjust_'):
            quota = max(1,len(self.groups['Adjust.all'])//4)
            for i in self.groups['Adjust.all'][:quota]:
                c = self.plan['candidates'][i];p = np.array(c['remove_coords'][0]);t=np.array(c['add_coords'][0]);d=t-p
                if profile=='adjust_original':directions=[d]
                elif profile=='adjust_reverse':directions=[-d]
                elif profile=='adjust_orthogonal':directions=[v for v in DIRS if np.dot(d,v)==0]
                else:directions=[v for v in DIRS if not np.array_equal(v,d)]
                attempted += 1
                choices = [p+v for v in directions if tuple(p) in occupied and self.legal_target(p+v,occupied)]
                if not choices:continue
                target = min(choices,key=lambda q:(*self.cost(q),self.pattern_cost([p],[q],occupied),tuple(q)))
                extra.append(edit('Adjust',[p],[target],tag=f'{profile}:{i}'))
                occupied.remove(tuple(p));occupied.add(tuple(target));changed += 1
                provenance.append(dict(original_index=i,source=p.tolist(),original=t.tolist(),new=target.tolist()))
        else:
            order = sorted(self.groups['Prune.all'],key=lambda i:self.deletion(self.plan['candidates'][i]['remove_coords'][0]),reverse=True)
            quota = max(1,len(order)//4)
            if profile=='coupled_relocation':quota=min(quota,len(self.groups['Add.right'])//4,len(self.groups['Adjust.all'])//4)
            used = set()
            for i in order[:quota]:
                p = np.array(self.plan['candidates'][i]['remove_coords'][0]);attempted += 1
                if profile=='coupled_relocation':
                    choices = [p+d for d in DIRS if self.legal_target(p+d,occupied)]
                    if not choices:continue
                    target = min(choices,key=lambda q:(*self.cost(q),self.pattern_cost([p],[q],occupied),tuple(q)))
                    replacements[i] = edit('Adjust',[p],[target],tag=f'{profile}:{i}')
                    # p is currently deleted in the starting Plan. Its new
                    # atomic relocation substitutes that original Prune.
                    occupied.add(tuple(target));changed += 1
                    provenance.append(dict(original_index=i,source=p.tolist(),new=target.tolist(),representation='Prune+Add as one bounded atomic Adjust'))
                    continue
                choices = self.siblings(p) if profile=='prune_sibling' else [p+d for d in DIRS]
                choices = [q for q in choices if tuple(q) in self.base_lookup and tuple(q) in occupied
                           and tuple(q) not in self.original_prunes and tuple(q) not in used]
                choices = [q for q in choices if self.deletion(q)<self.deletion(p)]
                if not choices:continue
                q = min(choices,key=lambda q:(*self.deletion(q),tuple(q)))
                replacements[i] = edit('Prune',[q],tag=f'{profile}:{i}')
                occupied.add(tuple(p));occupied.remove(tuple(q));used.add(tuple(q));changed += 1
                provenance.append(dict(original_index=i,original=p.tolist(),new=q.tolist(),outside_original_selected_Prune=True))
        return dict(profile=profile,replace=replacements,extra=extra,attempted=attempted,
                    changed=changed,provenance=provenance,original_keep_indices=self.keep)


class ReplacementStudy(GroupStudy):
    def __init__(self,folder):
        super().__init__(folder);self.limit=40;self.active=None;self.generated={}
        # Reuse previous Actual results only after inherited checkpoint/source,
        # native-weight and GT hash checks have succeeded.
        for c in json.loads((PREVIOUS/'validation9.json').read_text())['curves']:
            for r in c['original']+c['mine']:
                if sha256(r['gt'])!=r['gt_sha256']:raise RuntimeError('GT changed')
                self.exact_cache[r['gt'],r['voxel_size'],r['grid_hash']]=r
        for line in (PREVIOUS/'observations.jsonl').read_text().splitlines():
            r=json.loads(line)
            if r['gt'] in VALIDATION:
                if sha256(r['gt'])!=r['gt_sha256']:raise RuntimeError('GT changed')
                self.exact_cache[r['gt'],r['voxel_size'],r['grid_hash']]=r

    def plan(self,*args,**kwargs):
        return self.active if self.active is not None else super().plan(*args,**kwargs)

    def templates(self,gt,v):
        if (gt,v)not in self.generated:
            existing=self.folder/'generation'/(Path(gt).stem+'_'+str(v)+'.json')
            if existing.exists():
                saved=json.loads(existing.read_text())
                self.generated[gt,v]=saved['templates']
                for t in self.generated[gt,v].values():t['replace']={int(i):c for i,c in t['replace'].items()}
                return self.generated[gt,v]
            g=Generator(self,gt,v);started=time.perf_counter()
            self.generated[gt,v]={name:g.generate(name) for name in PROFILES}
            folder=self.folder/'generation';folder.mkdir(exist_ok=True)
            save_json(folder/(Path(gt).stem+'_'+str(v)+'.json'),dict(gt=gt,voxel=v,
                context_seconds=g.generation_seconds,proposal_seconds=time.perf_counter()-started,
                prior='empirical parent masks only; NEVER interpreted as native Actual rate',
                deletion_proxy='GT nearest/second-nearest UNEDITED grid; NOT final decoded D2',
                pool_scope='outside original selected Prune Plan; full internal unselected Network pool was not captured',
                templates=self.generated[gt,v]))
        return self.generated[gt,v]

    def replacement(self,gt,v,profiles,label='replacement'):
        base,plan,groups=self.partition(gt,v)
        if profiles==('restore_add',):return self.evaluate(gt,v,['Adjust.all'],label)
        if profiles==('restore_adjust',):return self.evaluate(gt,v,['Add.right'],label)
        templates=self.templates(gt,v); changes={};extra=[]
        for name in profiles:
            t=templates[name]
            for i,c in t['replace'].items():
                if i in changes:raise RuntimeError('Two profiles replace the same original action')
                changes[i]=c
            extra+=t['extra']
        keep=set(range(len(plan['candidates'])))-set(groups['Add.right']+groups['Adjust.all'])
        candidates=[changes.get(i,c) for i,c in enumerate(plan['candidates']) if i in keep]+extra
        candidates.sort(key=lambda c:['Add','Prune','Adjust'].index(c['operation']))
        edited,requested_audit=compose(base,candidates)
        rejected=requested_audit['dependency_rejections']
        candidates=[candidates[i] for i in requested_audit['accepted_indices']]
        final,audit=compose(base,candidates)
        assert rowhash(final)==rowhash(edited) and not audit['dependency_rejections']
        for op,count in audit['counts'].items():
            assert count<=plan['selected_counts'][op],(op,count,plan['selected_counts'])
        assert len(edited)>0 and np.all(edited>=base.min(0)) and np.all(edited<=base.max(0))
        newplan=dict(plan,candidates=candidates,full_grid_hash=rowhash(edited),selection='Frozen NN + fixed local replacement profiles',
                     source_original_plan=plan['file'],profiles=list(profiles),proposal_audit=requested_audit)
        folder=self.folder/'replacement_plans';folder.mkdir(exist_ok=True)
        f=folder/(Path(gt).stem+'_'+str(v)+'_'+'+'.join(profiles)+'.json')
        newplan['file']=str(f)
        if f.exists():
            prior=json.loads(f.read_text())
            if prior['candidates']!=candidates or prior['full_grid_hash']!=rowhash(edited):
                raise RuntimeError('Existing replacement Plan differs; never overwrite')
        else:save_json(f,dict(newplan,actual_replay_audit=audit))
        key=(gt,v,rowhash(edited))
        if key in self.exact_cache:
            row=dict(self.exact_cache[key],operation_audit=audit,measurement_reused=True);self.reused+=1
        else:
            self.active=newplan
            try:row=Study.measure(self,gt,v,label=label,case=dict(profiles=profiles,source_plan=str(f)))
            finally:self.active=None
            self.exact_cache[key]=row
        row=dict(row,profiles=list(profiles),label=label,replacement_plan=str(f),operation_audit=audit,
                 proposal_dependency_rejections=rejected)
        with (self.folder/'replacement_observations.jsonl').open('a')as f:f.write(json.dumps(json_safe(row))+'\n')
        print('REPLACEMENT',Path(gt).stem,v,profiles,row['bits'],row['d1_psnr'],row['d2_psnr'],audit['counts'],flush=True)
        return row


def assess(rows,starting,anchors):
    values={m:[] for m in ('d1','d2')};retention=[];per_frame={}
    for r in rows:
        s=starting[r['gt'],r['voxel_size']]
        q,old=scores(r,anchors[r['gt']]),scores(s,anchors[r['gt']])
        if q is None or old is None:return dict(eligible=False,objective=1e6,reason='Outside GT quality support; no extrapolation')
        per_frame.setdefault(r['gt'],{m:[] for m in values})
        for m in values:
            delta=q[m]['log']-old[m]['log'];values[m].append(delta);per_frame[r['gt']][m].append(delta)
        gt=next(x for x in anchors[r['gt']] if x['voxel_size']==r['voxel_size'])
        retention.append((gt['bits']-r['bits'])/(gt['bits']-s['bits']))
    mean={m:float(np.mean(a)) for m,a in values.items()}
    good=all(np.mean(a)<-.0002 for f in per_frame.values() for a in f.values()) and np.mean(retention)>=.75
    return dict(eligible=bool(good),objective=float(np.mean(list(mean.values()))),mean_log_change=mean,
                starting_bit_saving_retained=float(np.mean(retention)),per_frame_log_change={k:{m:float(np.mean(a)) for m,a in f.items()} for k,f in per_frame.items()})


def execute(study):
    anchors={gt:[Pilot.measure(study,gt,v,True) for v in NINE] for gt in VALIDATION}
    full={(gt,v):study.evaluate(gt,v,label='Original') for gt in VALIDATION for v in SIZES}
    starting={(gt,v):study.evaluate(gt,v,['Add.right','Adjust.all'],label='Starting') for gt in VALIDATION for v in SIZES}
    controls=[];policies=[]
    for name in ('restore_add','restore_adjust'):
        rows=[study.replacement(gt,2.,(name,),label='control') for gt in VALIDATION]
        controls.append(dict(profiles=[name],rows=rows,screen=assess(rows,starting,anchors)))
    # Build all local alternatives once per frame/grid, then reuse them.
    by={name:[] for name in PROFILES}
    for gt in VALIDATION:
        for name in PROFILES:by[name].append(study.replacement(gt,2.,(name,),label='screen'))
    for name in PROFILES:policies.append(dict(profiles=[name],rows=by[name],screen=assess(by[name],starting,anchors)))
    ranked=sorted(policies,key=lambda p:p['screen']['objective']);shortlist=[]
    for p in ranked:
        if not shortlist or family(p['profiles'][0])!=family(shortlist[0]['profiles'][0]):shortlist.append(p)
        if len(shortlist)==2:break
    # Examine endpoints even if voxel2 is inconclusive, without expanding the
    # fixed candidate family. Only two profiles get this follow-up.
    for p in shortlist:
        p['rows'] += [study.replacement(gt,v,tuple(p['profiles']),label='cross_voxel') for gt in VALIDATION for v in (1.,3.)]
        p['pilot']=assess(p['rows'],starting,anchors)
    if len(shortlist)==2:
        pair=shortlist[0]['profiles']+shortlist[1]['profiles']
        rows=[study.replacement(gt,v,tuple(pair),label='combination') for gt in VALIDATION for v in SIZES]
        shortlist.append(dict(profiles=pair,rows=rows,pilot=assess(rows,starting,anchors)))
    save_json(study.folder/'pilot_results.json',dict(anchors=anchors,original=list(full.values()),starting=list(starting.values()),controls=controls,policies=policies,expanded=shortlist))
    good=sorted([p for p in shortlist if p['pilot']['eligible']],key=lambda p:p['pilot']['objective'])
    if not good:
        save_json(study.folder/'decision.json',dict(advance=False,reason='No fixed profile improves BOTH metrics on BOTH frames across1/2/3 while retaining75% starting bit savings',new_BD_measured=False,independent_test_run=False))
        return
    selected=good[0]['profiles']
    save_json(study.folder/'fixed_policy.json',dict(profiles=selected,chosen_on_Validation_only=True,
        inference='One frozen NN Plan plus deterministic local replacements; zero Actual candidate search at inference',
        extra_index_bits=0,decoder='Final edited cloud is directly coded; rule and candidate index are not decoder inputs'))
    validation9(study,anchors,selected)


def validation9(study,anchors,selected):
    study.limit=study.fresh['actual_encodes']+12
    curves=[]
    for gt in VALIDATION:
        rows=[study.replacement(gt,v,tuple(selected),label='Validation9') for v in NINE]
        previous=next(c for c in json.loads((PREVIOUS/'validation9.json').read_text())['curves'] if c['gt']==gt)
        curves.append(dict(gt=gt,baseline=anchors[gt],original=previous['original'],starting=previous['mine'],mine=rows,
            original_BD=curve_results(anchors[gt],previous['original']),starting_BD=curve_results(anchors[gt],previous['mine']),new_BD=curve_results(anchors[gt],rows)))
    means={field:{m:float(np.mean([c[field][m]['akima']['bd_rate_percent'] for c in curves]))
                  if all(c[field][m]['akima']['status']=='ok' for c in curves) else None for m in ('d1','d2')}
           for field in ('original_BD','starting_BD','new_BD')}
    save_json(study.folder/'validation9.json',dict(curves=curves,means=means))
    save_json(study.folder/'decision.json',dict(advance=True,profiles=selected,new_BD_measured=True,mean_BD=means,
        independent_test_run=False,scope='Validation discovery only; independent generalization not established'))


def cover_add(parent):
    """Four extra points ensure that training-voxel Add recovery is tested.

    This follow-up is declared before its measurements and remains within the
    user40-encode pilot budget. Parent observations are immutable.
    """
    data=json.loads((parent/'pilot_results.json').read_text())
    if any(family(p['profiles'][0])=='add' for p in data['expanded']):
        raise RuntimeError('Add already covered at1/2/3; no redundant follow-up')
    source=min([p for p in data['policies'] if family(p['profiles'][0])=='add'],key=lambda p:p['screen']['objective'])
    folder=parent/'add_coverage';initial(folder)
    for name in ('normal_convention_v2.json','metric_release_control.json'):shutil.copyfile(ARCHIVE/name,folder/name)
    protected=json.loads((parent/'protected_extended.json').read_text())
    for f in parent.glob('*.json'):protected[str(f)]=sha256(f)
    save_json(folder/'protected_extended.json',protected)
    save_json(folder/'coverage_protocol.json',dict(parent=str(parent),profiles=source['profiles'],sizes=[1.,3.],
        new_encode_cap=4,reason='Check Add replacements at training voxel1 even when voxel2 rank did not shortlist Add',
        parent_encodes=sum(json.loads(p.read_text())['actual_encodes'] for p in parent.glob('pilot_timings*.json')),
        source_sha256=sha256(__file__),selection_rule_unchanged=True))
    study=ReplacementStudy(folder);study.limit=4
    for f in (parent/'generation').glob('*.json'):
        r=json.loads(f.read_text());templates=r['templates']
        for t in templates.values():t['replace']={int(i):c for i,c in t['replace'].items()}
        study.generated[r['gt'],r['voxel']]=templates
    for line in (parent/'replacement_observations.jsonl').read_text().splitlines():
        r=json.loads(line);study.exact_cache[r['gt'],r['voxel_size'],r['grid_hash']]=r
    try:
        starting={(r['gt'],r['voxel_size']):r for r in data['starting']}
        p=copy.deepcopy(source)
        p['rows'] += [study.replacement(gt,v,tuple(p['profiles']),label='add_coverage') for gt in VALIDATION for v in (1.,3.)]
        p['pilot']=assess(p['rows'],starting,data['anchors']);data['expanded'].append(p)
        save_json(folder/'pilot_results.json',data)
        good=sorted([p for p in data['expanded'] if p['pilot']['eligible']],key=lambda p:p['pilot']['objective'])
        if good:
            selected=good[0]['profiles']
            save_json(folder/'fixed_policy.json',dict(profiles=selected,chosen_on_Validation_only=True,extra_index_bits=0,
                inference='One frozen NN Plan plus deterministic replacements; no Actual candidate search at inference'))
            validation9(study,data['anchors'],selected)
        else:
            save_json(folder/'decision.json',dict(advance=False,new_BD_measured=False,independent_test_run=False,
                reason='No fixed replacement profile passed joint per-frame RD improvement across1/2/3, including Add follow-up'))
    finally:study.close()
    changed=[p for p,h in protected.items() if sha256(p)!=h]
    save_json(folder/'integrity.json',dict(protected_files=len(protected),changed=changed));assert not changed
    save_json(folder/'completed.json',dict(actual_experiment_completed=True))
    print('ADD_COVERAGE',folder,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    parser.add_argument('--resume-validation',type=Path,help='Continue saved fixed-policy Validation; completed Actual observations are reused')
    parser.add_argument('--cover-add',type=Path,help='At most4 extra Actuals, only when initial shortlist omitted Add at1/3')
    args=parser.parse_args()
    if args.cover_add:
        cover_add(args.cover_add);return
    if args.resume_validation:
        folder=args.resume_validation
        if (folder/'validation9.json').exists():raise FileExistsError('Validation already complete')
        policy=json.loads((folder/'fixed_policy.json').read_text())['profiles']
        anchors=json.loads((folder/'pilot_results.json').read_text())['anchors']
        save_json(folder/'continuation_source.json',dict(source_sha256=sha256(__file__),reason='Reuse saved Plans for conditional9; proposal and selection equations unchanged'))
        study=ReplacementStudy(folder)
        try:validation9(study,anchors,policy)
        finally:study.close()
        protected=json.loads((folder/'protected_extended.json').read_text())
        changed=[p for p,h in protected.items() if sha256(p)!=h]
        save_json(folder/'integrity.json',dict(protected_files=len(protected),changed=changed))
        if changed:raise RuntimeError('Protected files changed')
        save_json(folder/'completed.json',dict(actual_experiment_completed=True))
        return
    folder=args.output or Path(tempfile.mkdtemp(prefix='20261201_replacement_rd_',dir='/data/maejima/log/independent_experiments'))/'study'
    initial(folder)
    for name in ('normal_convention_v2.json','metric_release_control.json'):shutil.copyfile(ARCHIVE/name,folder/name)
    protected=json.loads((folder/'protected_before.json').read_text())
    for p in list(PREVIOUS.glob('*.json'))+list((PREVIOUS/'final_report').glob('*'))+list((PREVIOUS/'technical_report').glob('*'))+[ROOT/'experiments'/n for n in ('route4_group_rd.py','route4_group_rd_report.py','route4_quality_match.py')]:
        if p.is_file():protected[str(p)]=sha256(p)
    save_json(folder/'protected_extended.json',protected)
    save_json(folder/'replacement_protocol.json',dict(checkpoint='20261104/174041/42.pth',AE=0,SR=2,sizes=SIZES,
        validation=VALIDATION,profiles=PROFILES,seed='No random generation',new_encode_cap=40,
        planned_pilot_upper_bound=32,follow_up='Top2 distinct operation families at1/3; one combination only',
        adoption='Both D1/D2 matched-quality improve by>0.0002log10 on each frame averaged over1/2/3; retain>=75% starting bit savings',
        conditional9_budget=12,previous=str(PREVIOUS),source_sha256=sha256(__file__),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)))
    print('OUTPUT',folder,flush=True);study=ReplacementStudy(folder)
    try:execute(study)
    finally:study.close()
    changed=[p for p,h in protected.items() if sha256(p)!=h]
    save_json(folder/'integrity.json',dict(protected_files=len(protected),changed=changed))
    if changed:raise RuntimeError('Protected files changed')
    save_json(folder/'completed.json',dict(actual_experiment_completed=True))


if __name__=='__main__':main()
