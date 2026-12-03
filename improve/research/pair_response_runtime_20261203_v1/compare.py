"""Compare newly produced real-input execution results; no model execution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(dataset, kind, arm='pair_response_aligned'):
    plan = json.loads((HERE/'plan.json').read_text())
    base = HERE/'runs'/f'{dataset}_{kind}_original_one_{arm}'
    reference_report = json.loads((base/'result.json').read_text())
    assert sha(base/'diagnostic.npz') == reference_report['diagnostic_sha256']
    comparisons = []
    with np.load(base/'diagnostic.npz', allow_pickle=False) as reference:
        for mode in ('packed', 'checkpoint'):
            directory = HERE/'runs'/f'{dataset}_{kind}_{mode}_one_{arm}'
            report = json.loads((directory/'result.json').read_text())
            assert sha(directory/'diagnostic.npz') == report['diagnostic_sha256']
            for name in ('parameter_names', 'active_parameters', 'parameter_elements', 'plan_sha256', 'source_tag',
                         'all_candidates', 'all_donors', 'support_pairs'):
                assert reference_report[name] == report[name], (mode, name)
            details = {}
            with np.load(directory/'diagnostic.npz', allow_pickle=False) as actual:
                assert set(actual.files) == set(reference.files)
                assert np.array_equal(reference['projection'], actual['projection'])
                for key in reference.files:
                    if key == 'projection':
                        continue
                    expected, value = reference[key], actual[key]
                    assert value.shape == expected.shape
                    difference = value.astype(np.float64) - expected.astype(np.float64)
                    maximum = float(np.max(np.abs(difference), initial=0.))
                    norm = float(np.linalg.norm(expected.astype(np.float64).ravel()))
                    relative_l2 = float(np.linalg.norm(difference.ravel()) / max(norm, 1e-30))
                    coordinate_pass = bool(np.all(np.abs(difference) <= plan['comparison_atol'] + plan['comparison_rtol']*np.abs(expected)))
                    # A small tensor still needs its derivative path to agree.
                    relative_pass = relative_l2 <= plan['gradient_relative_l2_max'] if norm > 1e-10 else maximum <= 1e-10
                    details[key] = dict(coordinates=int(value.size), maximum_absolute_error=maximum,
                                        reference_l2_norm=norm, relative_l2_error=relative_l2,
                                        passed=coordinate_pass and relative_pass)
            comparisons.append(dict(mode=mode, passed=all(d['passed'] for d in details.values()), details=details,
                                    forward_seconds=report['forward_seconds'], backward_seconds=report['backward_seconds'],
                                    peak_rss_bytes=report['peak_rss_bytes'],
                                    source_rss_ratio=reference_report['peak_rss_bytes']/report['peak_rss_bytes'],
                                    source_runtime_ratio=(reference_report['forward_seconds']+reference_report['backward_seconds'])/
                                                         (report['forward_seconds']+report['backward_seconds'])))
    result = dict(dataset=dataset, kind=kind, arm=arm, passed=all(c['passed'] for c in comparisons),
                  original_forward_seconds=reference_report['forward_seconds'], original_backward_seconds=reference_report['backward_seconds'],
                  original_peak_rss_bytes=reference_report['peak_rss_bytes'], comparisons=comparisons,
                  plan_sha256=sha(HERE/'plan.json'), comparison_source_sha256=sha(__file__),
                  newly_executed_real_input_equivalence=True, independent_math_or_scientific_qualification=False,
                  validation_labels_read=False, test_arrays_read=False, optimizer_updates=0, performance_gain_established=False)
    path = HERE/f'comparison_{dataset}_{kind}_{arm}.json'
    with path.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print('REAL_INPUT_EQUIVALENCE', dataset, kind, arm, 'passed', result['passed'],
          [(c['mode'], round(c['source_rss_ratio'], 2), round(c['source_runtime_ratio'], 2)) for c in comparisons])
    if not result['passed']:
        for c in comparisons:
            for key, value in c['details'].items():
                if not value['passed']:
                    print('FAILURE', c['mode'], key, value)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--kind', required=True)
    parser.add_argument('--arm', default='pair_response_aligned')
    args = parser.parse_args()
    compare(args.dataset, args.kind, args.arm)
