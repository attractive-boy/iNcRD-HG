"""Join completed diagnostic receipts and existing aggregate benchmark metadata."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    destination = HERE/'summary.json'
    assert not destination.exists()
    controller = read(HERE/'controller_status.json')
    assert controller['state'] == 'complete' and len(controller['completed']) == 24 and len(controller['preserved']) == 3
    assert all(r['exit_code'] == 0 for r in controller['completed'])
    for path, digest in controller['comparison_hashes'].items():
        assert sha(path) == digest and read(path)['passed']
    gpu = HERE/'gpu_diagnostic_configured'
    completion = read(gpu/'completion.json')
    assert completion['passed'] and completion['cases'] == 6
    for path, digest in completion['record_sha256'].items():
        assert sha(path) == digest and read(path)['passed']
    full = HERE/'runs/MDS_rna_checkpoint_all_pair_response_aligned'
    full_result = read(full/'result.json')
    assert full_result['passed'] and full_result['query_count'] == 128
    assert sha(full/'diagnostic.npz') == full_result['diagnostic_sha256']
    full_gpu = HERE/'gpu_full_context'
    assert read(full_gpu/'completion.json')['passed']
    full_gpu_result = read(full_gpu/'MDS_rna.json')
    assert full_gpu_result['passed'] and full_gpu_result['query_count'] == 128
    table = []
    for dataset in ('MiDrug', 'MDR', 'MDS'):
        for kind in ('rna', 'drug'):
            original = read(HERE/f'comparison_{dataset}_{kind}_pair_response_aligned.json')
            checkpoint = next(r for r in original['comparisons'] if r['mode'] == 'checkpoint')
            device = read(gpu/f'{dataset}_{kind}.json')
            table.append(dict(dataset=dataset, kind=kind,
                              original_cpu_seconds=original['original_forward_seconds']+original['original_backward_seconds'],
                              checkpoint_cpu_seconds=checkpoint['forward_seconds']+checkpoint['backward_seconds'],
                              original_cpu_peak_rss_gib=original['original_peak_rss_bytes']/2**30,
                              checkpoint_cpu_peak_rss_gib=checkpoint['peak_rss_bytes']/2**30,
                              cpu_peak_rss_reduction=checkpoint['source_rss_ratio'],
                              gpu_seconds=device['forward_seconds']+device['backward_seconds'],
                              gpu_peak_reserved_gib=device['peak_reserved_bytes']/2**30))
    benchmark = HERE.parent/'qemf_coldstart_20261128/robust_round/weighted_prevalence_round/reports/complete/comparison_with_best_available.csv'
    primary = [r for r in csv.DictReader(benchmark.open()) if r['status'] == 'primary']
    assert len(primary) == 72
    gaps = [dict(protocol=r['protocol'], kind=r['kind'], dataset=r['dataset'], metric=r['metric'],
                 value=float(r['value']), best_comparator=r['best_comparator'],
                 comparator_value=float(r['comparator_value']), delta=float(r['delta'])) for r in primary]
    best = sum(r['delta'] >= -1e-12 for r in gaps)
    assert best == 11
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), CPU_per_query_equivalence_groups=9,
                  CPU_new_subprocess_exits=24, CPU_preceding_completed_probes_preserved=3,
                  GPU_per_query_equivalence_groups=6, full_context_queries=128,
                  full_context_complete_candidates=140, full_context_complete_donors=509,
                  full_context_cpu_result={k:full_result[k] for k in ('forward_seconds', 'backward_seconds', 'peak_rss_bytes')},
                  full_context_gpu_result={k:full_gpu_result[k] for k in ('forward_seconds', 'backward_seconds', 'peak_reserved_bytes', 'peak_allocated_bytes')},
                  runtime_table=table, cycle_identity_failed_inputs=read(HERE/'cycle_identity_audit.json')['content_isolation_failed_inputs'],
                  canonical_best_comparisons=best, canonical_primary_comparisons=72,
                  largest_declared_comparator_gaps=sorted(gaps, key=lambda r:r['delta'])[:8],
                  benchmark_sha256=sha(benchmark), optimizer_updates=0, scientific_fits=0,
                  new_predictive_metrics=False, new_performance_gain_established=False,
                  independent_real_context_math_or_optimizer_qualification=False,
                  frozen_cycle_or_old_programme_modified=False, manuscript_modified=False,
                  all_three_dataset_best_performance_goal_achieved=False,
                  source_and_report_hashes={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*')
                                           if p.is_file() and p.suffix in ('.py', '.json') and '__pycache__' not in p.parts})
    with destination.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print('RUNTIME_SUMMARY_COMPLETE', 'CPU groups9 GPU groups6 full queries128;', 'canonical best11/72; no new predictive gain')


if __name__ == '__main__':
    main()
