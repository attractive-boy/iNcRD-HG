"""Separate GPU execution check of fresh CPU diagnostic equations, no fit."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import model
import profile as cpu_profile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as output:
        json.dump(value, output, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='gpu_diagnostic')
    parser.add_argument('--queries', choices=('one', 'all'), default='one')
    parser.add_argument('--dataset', choices=('MiDrug', 'MDR', 'MDS'))
    parser.add_argument('--kind', choices=('rna', 'drug'))
    args = parser.parse_args()
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8', ':16:8'), 'Set deterministic CuBLAS workspace before creating a CUDA context'
    plan = json.loads((HERE/'plan.json').read_text())
    for path, digest in plan['sources'].items():
        assert sha(path) == digest, path
    destination = HERE/args.output_dir
    destination.mkdir(exist_ok=False)
    snapshot = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
    first = snapshot.splitlines()[0].split(',')
    assert int(first[-1]) >= 24000, 'Separate diagnostic requires 24,000 MiB of current free physical GPU memory'
    gpu_plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(__file__),
                    cpu_plan_sha256=sha(HERE/'plan.json'), gpu_index=0, gpu_uuid=first[1].strip(),
                    initial_gpu_snapshot=snapshot, maximum_reserved_bytes=16*2**30,
                    tf32_enabled=False, deterministic_algorithms=True,
                    cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    queries=args.queries, dataset_filter=args.dataset, kind_filter=args.kind,
                    scope='Fresh real-input execution equivalence against newly generated CPU originals; no optimizer or fit',
                    cpu_gradient_reference_only=True, diagnostic_state_scientific_initialization_forbidden=True,
                    independent_equation_or_training_qualification=False)
    write(destination/'plan.json', gpu_plan)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    records = []
    for entry in plan['selected']:
        dataset, kind = entry['dataset'], entry['kind']
        if args.dataset and args.dataset != dataset:
            continue
        if args.kind and args.kind != kind:
            continue
        arm = 'pair_response_aligned'
        cpu_mode = 'original' if args.queries == 'one' else 'checkpoint'
        reference_dir = HERE/'runs'/f'{dataset}_{kind}_{cpu_mode}_{args.queries}_{arm}'
        if not (reference_dir/'result.json').exists():
            raise RuntimeError('CPU references must have genuinely completed before GPU checks')
        reference_report = json.loads((reference_dir/'result.json').read_text())
        assert sha(reference_dir/'diagnostic.npz') == reference_report['diagnostic_sha256']
        banks = []
        for record in entry['banks']:
            assert sha(record['path']) == record['sha256']
            with np.load(record['path'], allow_pickle=False) as z:
                bank = {k: torch.tensor(z[k], device='cuda:0', dtype=torch.long if np.issubdtype(z[k].dtype, np.integer) else torch.float32)
                        for k in cpu_profile.FIELDS}
            for key in ('raw', 'node', 'edge'):
                bank[key].requires_grad_(True)
            banks.append(bank)
        assert sha(entry['support_path']) == entry['support_sha256']
        with np.load(entry['support_path'], allow_pickle=False) as z:
            pair, label = z['train_pairs'].copy(), z['train_y'].copy()
        side = 0 if kind == 'rna' else 1
        donors = np.unique(pair[:, side])
        observed = np.zeros((len(donors), entry['candidate_count']), np.float64)
        positive = np.zeros_like(observed)
        rr, cc = np.searchsorted(donors, pair[:, side]), pair[:, 1-side]
        observed[rr, cc], positive[rr, cc] = 1., label
        groups, _, authority = cpu_profile.identities(dataset, kind)
        assert authority == entry['group_authority_sha256']
        dimensions = [(b['raw'].shape[1], b['node'].shape[1], b['edge'].shape[2]) for b in banks]
        torch.manual_seed(plan['seed'])
        net = model.PackedPairConditionedResponseField(dimensions, arm=arm, width=plan['width'], initial_gain=plan['initial_gain']).float().cuda(0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)
        started = time.perf_counter()
        with np.load(reference_dir/'diagnostic.npz', allow_pickle=False) as reference:
            projection = torch.tensor(reference['projection'], device='cuda:0')
            queries = [entry['diagnostic_query_id']] if args.queries == 'one' else entry['query_ids']
            result = net(banks, torch.tensor(queries, device='cuda:0'), torch.tensor(donors, device='cuda:0'),
                         torch.tensor(observed, device='cuda:0'), torch.tensor(positive, device='cuda:0'), torch.zeros_like(projection),
                         group_ids=groups, alias_authority_sha256=authority,
                         support_chunk=plan['support_chunk'], target_chunk=plan['target_chunk'])
            torch.cuda.synchronize(0)
            forward_seconds = time.perf_counter() - started
            objective = (result * projection).sum() + .01 * result.square().mean()
            backward_start = time.perf_counter()
            objective.backward()
            torch.cuda.synchronize(0)
            backward_seconds = time.perf_counter() - backward_start
            values = {'output': result.detach().cpu().numpy()}
            for name, parameter in net.named_parameters():
                value = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
                values['parameter_gradient.' + name] = value.cpu().numpy()
            for bank_index, bank in enumerate(banks):
                for key in ('raw', 'node', 'edge'):
                    values[f'input_gradient.{bank_index}.{key}'] = bank[key].grad.cpu().numpy()
            errors = {}
            for name, actual in values.items():
                expected = reference[name].astype(np.float64)
                difference = actual.astype(np.float64) - expected
                norm = float(np.linalg.norm(expected.ravel()))
                maximum = float(np.abs(difference).max(initial=0.))
                relative = float(np.linalg.norm(difference.ravel())/max(norm, 1e-30))
                coordinate_pass = bool(np.all(np.abs(difference) <= plan['comparison_atol'] + plan['comparison_rtol']*np.abs(expected)))
                relative_pass = relative <= plan['gradient_relative_l2_max'] if norm > 1e-10 else maximum <= 1e-10
                errors[name] = dict(coordinates=int(actual.size), max_error=maximum, relative_l2=relative, passed=coordinate_pass and relative_pass)
        reserved = int(torch.cuda.max_memory_reserved(0))
        row = dict(dataset=dataset, kind=kind, arm=arm, queries=args.queries, query_count=len(queries),
                   CPU_reference_mode=cpu_mode, passed=all(e['passed'] for e in errors.values()) and reserved<=gpu_plan['maximum_reserved_bytes'],
                   forward_seconds=forward_seconds, backward_seconds=backward_seconds, peak_reserved_bytes=reserved,
                   peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)), errors=errors,
                   CPU_reference_sha256=reference_report['diagnostic_sha256'], validation_labels_read=False,
                   test_arrays_read=False, optimizer_updates=0, predictive_metrics=False)
        write(destination/f'{dataset}_{kind}.json', row)
        records.append(row)
        print('GPU_REAL_INPUT_EQUIVALENCE', dataset, kind, row['passed'], 'seconds', round(forward_seconds+backward_seconds, 3),
              'reserved_GiB', round(reserved/2**30, 3), flush=True)
        if not row['passed']:
            print('FAILED_COORDINATES', {k:v for k,v in errors.items() if not v['passed']}, flush=True)
            raise RuntimeError('Preserve failed GPU diagnostic; do not automatically retry or relax tolerances')
        del net, banks, result, objective, projection, values
        torch.cuda.empty_cache()
    write(destination/'completion.json', dict(passed=True, cases=len(records), completed_utc=datetime.now(timezone.utc).isoformat(),
                                            record_sha256={str(destination/f'{r["dataset"]}_{r["kind"]}.json'):
                                                            sha(destination/f'{r["dataset"]}_{r["kind"]}.json') for r in records},
                                            optimizer_updates=0, scientific_fits=0, performance_gain_established=False))


if __name__ == '__main__':
    main()
