"""Analyze all capped results, including worse curves; never mutate experiments."""
import json,math,collections,statistics,csv,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
sys.path.insert(0,str(OUT.parents[1]))
from experiments.native_rd_search.pilot import header
def mean(xs):return statistics.mean(xs) if xs else None
def summarize(root,limit=None):
    paths=sorted(root.glob('curve_*.json'))
    if limit is not None:paths=paths[:limit]
    records=[];by_frame={};counts=collections.Counter()
    probabilities=[];error=[];reference_error=[];amounts=collections.defaultdict(set);prunes=set();plans=set();candidates=set();selection_changes=[]
    bins=collections.defaultdict(collections.Counter);requested=collections.defaultdict(set);initial_points={};prune_amounts=[]
    clipping=collections.Counter();initial={};families={k:collections.Counter() for k in ['root','basic','additional_selected']}
    for f in root.glob('initial_training_*.json'):
        v=json.loads(f.read_text());initial[v['summary']['series']]=v['summary']
        initial_points.update({(v['summary']['series'],p['q']):p for p in v['points']})
    for f in paths:
        v=json.loads(f.read_text());s=v['summary'];records.append(s)
        frame=s['series'];by_frame.setdefault(frame,[]).append({k:s[k] for k in ('curve','d1','d2','j_bd','epsilon')})
        for name,g in s.get('gradient_audit',{}).items():clipping[name]+=int(g['norm']>1)
        for p,t in zip(v['points'],s.get('bd_teachers',[])):
            counts['points']+=1;counts['observer_explored']+=int(p['observer_sampled'])
            counts['first_explored']+=int(p['first_exploration_branch']);counts['proposal_explored']+=int(p['proposal_exploration_branch'])
            counts['proposal_sampled_eligible']+=int(p['proposal_exploration_branch'] and bool(p.get('report44_proposal_probability_audit')))
            counts['selector_random_with_alternatives']+=int(p['selection']['exploration_branch'] and len(p['candidate_details'])>0)
            counts['selector_changed_greedy_action']+=int(p['selection']['deviated_from_greedy'])
            counts['measured_candidates']+=len(p['candidate_details'])
            families['root'][p['root_action'].get('family',p['root_action'].get('kind','unknown'))]+=1
            families['basic'][p['first_action'].get('family','unknown')]+=1
            families['additional_selected'][p['family']]+=1
            counts['invalid_counterfactual_keep']+=int('invalid_keep' in t)
            prunes.add((frame,p['q'],p['prune_hash']));plans.add((frame,p['q'],p['final_plan_sha256']))
            reference_point=initial_points[frame,p['q']]
            counts['prune_differs_initial']+=int(p['prune_hash']!=reference_point['prune_hash'])
            counts['plan_differs_initial']+=int(p['final_plan_sha256']!=reference_point['final_plan_sha256'])
            n0=header(p['observation_physical']['streams'][1])['counts'][0]
            n0_ref=header(reference_point['observation_physical']['streams'][1])['counts'][0]
            prune_amounts.append(dict(frame=frame,q=p['q'],curve=s['curve'],sampled=p['observer_sampled'],removed=p['input_n0']-n0,initial_removed=reference_point['input_n0']-n0_ref))
            for op,a in (p.get('observer_amount') or {}).items():
                if p['observer_sampled']:
                    amounts[op].add((int(a['index']),round(a['ratio'],8)));bins[op][int(a['index'])]+=1
            if p['observer_sampled']:
                for trace in p['observer_trace']:requested[trace['operation']].add(trace['requested'])
            pred={c['id']:c for c in p['candidate_details']}
            labelled={c['id']:c for c in t.get('candidates',[]) if 'true_gains' in c}
            if 'invalid_keep' not in t:
                assert len(t.get('candidates',[]))==len(p['candidate_details']),'Every measured candidate must retain its valid/invalid teacher record'
            if pred and 'invalid_keep' not in t and all('report44_reference_predicted_gain' in c for c in pred.values()):
                ordered=p['candidate_details'];now=[0.]+[min(c['predicted_gain']) for c in ordered];ref=[0.]+[min(c['report44_reference_predicted_gain']) for c in ordered]
                true=[0.]+[min(labelled[c['id']]['true_gains']) if c['id'] in labelled else None for c in ordered]
                ref_best=max(range(len(ref)),key=ref.__getitem__)
                current_best=p['selection']['exploit_index'];epsilon=p['epsilon'];n=len(now)
                sorted_now=sorted(now,reverse=True);sorted_ref=sorted(ref,reverse=True)
                counts['selector_argmax_changed_vs_initial_scorer']+=int(ref_best!=current_best)
                current_good=sum(epsilon/n+(1-epsilon if i==current_best else 0.) for i,c in enumerate(ordered,1) if c['id'] in labelled and labelled[c['id']]['both_improve'])
                reference_good=sum(epsilon/n+(1-epsilon if i==ref_best else 0.) for i,c in enumerate(ordered,1) if c['id'] in labelled and labelled[c['id']]['both_improve'])
                selection_changes.append(dict(curve=s['curve'],frame=frame,q=p['q'],current_good_mass=current_good,initial_scorer_good_mass=reference_good,
                    margin=sorted_now[0]-sorted_now[1],initial_scorer_margin=sorted_ref[0]-sorted_ref[1],
                    current_best=current_best,initial_scorer_best=ref_best,
                    scope='Actual selector conditional on this measured candidate set; not full proposal-space mass'))
                for i in range(len(true)):
                    for j in range(i):
                        if true[i] is None or true[j] is None or abs(true[i]-true[j])<=1e-8:continue
                        counts['ranking_pairs']+=1
                        counts['ranking_correct']+=int((now[i]-now[j])*(true[i]-true[j])>0)
                        counts['reference_ranking_correct']+=int((ref[i]-ref[j])*(true[i]-true[j])>0)
            for c in t.get('candidates',[]):
                if 'true_gains' not in c:counts['invalid_counterfactual']+=1;continue
                counts['candidates']+=1;candidates.add((frame,p['q'],c['id']))
                positive=c['both_improve'];counts['both_improve']+=int(positive)
                initial_ids={x['id'] for x in reference_point['candidate_details']}
                counts['new_candidate_vs_initial_same_q']+=int(c['id'] not in initial_ids)
                counts['new_both_improving_vs_initial_same_q']+=int(positive and c['id'] not in initial_ids)
                d=pred[c['id']]
                error.extend((a-b)**2 for a,b in zip(c['predicted_gains'],c['true_gains']))
                if 'report44_reference_predicted_gain' in d:
                    reference_error.extend((a-b)**2 for a,b in zip(d['report44_reference_predicted_gain'],c['true_gains']))
                counts['missed_positive']+=int(positive and min(c['predicted_gains'])<=0)
                counts['reference_missed_positive']+=int(positive and min(d.get('report44_reference_predicted_gain',c['predicted_gains']))<=0)
                probe=d.get('report44_probability_audit')
                if probe and p['proposal_exploration_branch']:
                    delta=probe['log_probability']-probe['reference_log_probability']
                    probabilities.append(dict(frame=frame,q=p['q'],curve=s['curve'],positive=positive,log_probability_delta=delta,
                        log_probability=probe['log_probability'],reference_log_probability=probe['reference_log_probability']))
                    counts['good_probability_increased']+=int(positive and delta>1e-8)
                    counts['good_probability_compared']+=int(positive)
    invalid=[dict(path=str(p),summary=json.loads(p.read_text())['summary']) for p in sorted(root.glob('invalid_curve_*.json'))]
    result=dict(root=str(root),curves=len(records),invalid_curves=invalid,initial_training=initial,by_frame=by_frame,counts=counts,
        curve_metrics=[{k:r[k] for k in ('curve','training_step','optimizer_updates','series','epsilon','temperature','d1','d2','j_bd','new_actual','trainable','updated','update_seconds','pg_loss','aux_loss','optimization_loss','scorer_loss','ranking_loss','main_peak_rss_mib')} for r in records],
        unique_prunes=len(prunes),unique_plans=len(plans),unique_candidates=len(candidates),selected_action_families=families,
        sampled_amount_values={op:len(values) for op,values in amounts.items()},
        sampled_amount_bins=bins,sampled_requested_counts={op:sorted(values) for op,values in requested.items()},actual_prune_amounts=prune_amounts,
        candidate_both_improving_fraction=counts['both_improve']/counts['candidates'] if counts['candidates'] else None,
        scorer_rmse=math.sqrt(mean(error)) if error else None,initial_scorer_same_input_rmse=math.sqrt(mean(reference_error)) if reference_error else None,
        probability_changes=probabilities,selector_good_probability_changes=selection_changes,clip_curve_counts=clipping,
        mean_transaction_seconds=mean([r['update_seconds'] for r in records]),
        actual_used=json.loads((root/'actual_budget.json').read_text())['used'] if (root/'actual_budget.json').exists() else None)
    result['frame_centered_curve_metrics']=[dict(curve=r['curve'],frame=r['series'],delta_initial_greedy_j=r['j_bd']-initial[r['series']]['j_bd']) for r in records]
    result['probability_progress']=[dict(curve=r['curve'],positive_count=len(v),
        mean_log_probability_delta=mean([p['log_probability_delta'] for p in v]),
        increased=sum(p['log_probability_delta']>1e-8 for p in v))
        for r in records for v in [[p for p in probabilities if p['curve']==r['curve'] and p['positive']]]]
    result['novelty_definition']='Candidate ID differs from initial greedy candidates of the same frame/q. Local both-axis improvement is versus current Anchor with other current RD points fixed; it is not necessarily a full-curve improvement over the initial model.'
    result['training_actual']=sum(r['new_actual'] for r in records)
    result['initialization_actual']=result['actual_used']-result['training_actual'] if result['actual_used'] is not None and limit is None else None
    return result

def main():
    output={};pairs=[]
    snapshot_path=OUT/'comparison8.json'
    snapshot=json.loads(snapshot_path.read_text()) if snapshot_path.exists() else {}
    for epsilon in (26,45,60):
        for learn in ('joint','none'):
            root=BASE/f'report44_e{epsilon}_{learn}_cpu'
            if (root/'history.json').exists():
                key=f'{epsilon}_{learn}';value=summarize(root,limit=8)
                value['actual_used_whole_run']=value['actual_used']
                if key in snapshot and snapshot[key]['curves']==8:
                    value['actual_used']=snapshot[key]['actual_used']
                    value['initialization_actual']=snapshot[key]['initialization_actual']
                output[key]=value
        if all(f'{epsilon}_{k}' in output for k in ('joint','none')):
            a=output[f'{epsilon}_joint'];b=output[f'{epsilon}_none']
            for x,y in zip(a['curve_metrics'],b['curve_metrics']):
                assert (x['curve'],x['series'],x['epsilon'],x['temperature'])==(y['curve'],y['series'],y['epsilon'],y['temperature'])
                pairs.append(dict(epsilon_initial=epsilon/100,curve=x['curve'],frame=x['series'],epsilon=x['epsilon'],temperature=x['temperature'],
                    trained_preupdate_j=x['j_bd'],fixed_theta0_j=y['j_bd'],delta_j=x['j_bd']-y['j_bd'],
                    delta_d1=x['d1']-y['d1'],delta_d2=x['d2']-y['d2'],
                    scope='Same frame/cycle/seed/noise schedule; trained theta_(t-1) versus theta0. Not final theta_t greedy.'))
    (OUT/'training_comparison.json').write_text(json.dumps(output,indent=2))
    (OUT/'same_epsilon_pairs.json').write_text(json.dumps(pairs,indent=2))
    curves=[dict(arm=key,**row) for key,value in output.items() for row in value['curve_metrics']]
    if curves:
        with (OUT/'curves_comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    print({k:dict(curves=v['curves'],actual=v['actual_used'],counts=v['counts']) for k,v in output.items()})
if __name__=='__main__':main()
