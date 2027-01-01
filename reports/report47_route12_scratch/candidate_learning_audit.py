"""Audit saved positive BD candidates against the fresh initial Actor on same states.

This is not an evaluation of an unseen frame, or a claim that every positive
candidate becomes more probable after every optimizer step.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def audit(root):
    observations = []
    invalid = []
    inputs = {}
    for path in sorted(root.glob('curve_*.json')):
        data = json.loads(path.read_text())
        if not data['summary'].get('valid'):
            invalid.append(dict(curve=data['summary']['curve'], reason=data['summary'].get('invalid_reason'), whole_curve=True))
            continue
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for point, teacher in zip(data['points'], data['summary']['bd_teachers']):
            details = {d['id']: d for d in point['candidate_details']}
            if 'invalid_keep' in teacher:
                invalid.append(dict(curve=data['summary']['curve'], q=teacher['q'], reason=teacher['invalid_keep']))
                continue
            for candidate in teacher['candidates']:
                if 'invalid' in candidate:
                    invalid.append(dict(curve=data['summary']['curve'], q=teacher['q'], candidate=candidate['id'], reason=candidate['invalid']))
                    continue
                detail = details[candidate['id']]
                probability = detail.get('report44_probability_audit')
                if probability is None:
                    continue
                delta = probability['log_probability'] - probability['reference_log_probability']
                observations.append(dict(curve=data['summary']['curve'], q=point['q'],
                    candidate=candidate['id'], both_improve=candidate['both_improve'],
                    true_gains=candidate['true_gains'], predicted_gains=candidate['predicted_gains'],
                    reference_predicted_gains=detail['report44_reference_predicted_gain'],
                    delta_log_probability=delta))
    positive = [x for x in observations if x['both_improve']]
    deltas = [x['delta_log_probability'] for x in positive]
    return dict(run=str(root), candidates=len(observations), positive_candidates=len(positive),
                positive_probability_increases=sum(x>0 for x in deltas),
                positive_probability_decreases=sum(x<0 for x in deltas),
                mean_positive_delta_log_probability=statistics.mean(deltas) if deltas else None,
                invalid_counterfactuals=invalid, observations=observations, input_sha256=inputs,
                scope='Current versus fresh initial Actor on the SAME saved rollout states before each update. '
                'Candidate quality uses measured complete-curve counterfactual BD. '
                'Not final greedy Validation, not a guarantee for every action/update.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    result = audit(a.run)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('observations','input_sha256')}, indent=2))


if __name__ == '__main__':
    main()
