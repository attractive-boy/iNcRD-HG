"""Train-only real-geometry profiling, with fresh discarded diagnostic states.

No query target, validation label, outer test, existing model state or optimizer
is read. The output projection is a diagnostic, never a performance metric.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIELDS = ('raw', 'node', 'edge', 'neighbours', 'mask', 'entity', 'ptr')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, indent=2, allow_nan=False)


def identities(dataset, kind):
    meta_path = ROOT/'mirna_baselines_20260928/data'/(dataset + '_entities.json')
    meta = read(meta_path)
    paths = [meta_path]
    if kind == 'rna':
        groups = meta['sequences']
    else:
        cross_path = ROOT/'drug_structure_crosswalk_20261129/crosswalk.json'
        cross = read(cross_path)
        lookup = {(r['identifier'], r['original_smiles']): r['key'] for r in cross['records']}
        groups = [lookup[p] for p in zip(meta['drug_ids'], meta['smiles'])]
        paths.append(cross_path)
    authority = hashlib.sha256(json.dumps({str(p): sha(p) for p in paths}, sort_keys=True).encode()).hexdigest()
    return groups, paths, authority


def prepare():
    assert not (HERE/'plan.json').exists()
    bank_file = ROOT/'original_local_content_bank_20261201_v1/result.json'
    row_file = ROOT/'native_strict_parent_rebuild_20261130/context_lock.json'
    banks = read(bank_file)['cases']
    rows = [r for r in read(row_file)['rows'] if r['scope'] == 'teacher']
    assert len(rows) == 120
    lengths = {}
    bank_records = {}
    for record in banks:
        assert sha(record['bank']['path']) == record['bank']['sha256']
        with np.load(record['bank']['path'], allow_pickle=False) as z:
            lengths[record['dataset'], record['kind']] = np.diff(z['ptr']).copy()
        bank_records[record['dataset'], record['kind']] = record['bank']
    geometry = []
    for row in rows:
        side = 0 if row['kind'] == 'rna' else 1
        path = row['input_lineage']['strict_focal_input_path']
        assert sha(path) == row['input_lineage']['strict_focal_input_sha256']
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == {'train_pairs', 'train_y'}
            pairs, labels = z['train_pairs'].copy(), z['train_y'].copy()
        donors = np.unique(pairs[:, side])
        lens = lengths[row['dataset'], row['kind']]
        query = max(row['queries'], key=lambda q: (lens[q], -q))
        donor_nodes = int(lens[donors].sum())
        entry = dict(tag=row['tag'], dataset=row['dataset'], kind=row['kind'], inner=row['inner'],
                     group=row['group'], support_path=path,
                     support_sha256=row['input_lineage']['strict_focal_input_sha256'],
                     query_ids=row['queries'], diagnostic_query_id=query, query_nodes=int(lens[query]),
                     donor_ids=donors.tolist(), donor_nodes=donor_nodes, candidate_count=row['candidate_count'],
                     observed_pairs=len(pairs), positive_pairs=int(labels.sum()),
                     per_query_attention_entries=int(lens[query])*donor_nodes*row['candidate_count'],
                     whole_context_attention_entries=int(lens[row['queries']].sum())*donor_nodes*row['candidate_count'])
        geometry.append(entry)
    selected = []
    sources = {str(p): sha(p) for p in (bank_file, row_file, Path(__file__), HERE/'model.py', model.SOURCE)}
    for dataset in ('MiDrug', 'MDR', 'MDS'):
        for kind in ('rna', 'drug'):
            matching = [g for g in geometry if (g['dataset'], g['kind']) == (dataset, kind)]
            entry = dict(max(matching, key=lambda g: (g['per_query_attention_entries'], g['tag'])))
            other = 'drug' if kind == 'rna' else 'rna'
            entry['banks'] = [bank_records[dataset, s] for s in (kind, other)]
            groups, paths, authority = identities(dataset, kind)
            assert not {groups[q] for q in entry['query_ids']} & {groups[d] for d in entry['donor_ids']}
            entry['group_authority_sha256'] = authority
            for path in paths:
                sources[str(path)] = sha(path)
            selected.append(entry)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), scope='Independent CPU runtime diagnostic; no scientific fit',
                sources=sources, geometry=geometry, selected=selected, seed=20261203,
                width=16, initial_gain=[.02, .02], support_chunk=64, target_chunk=32,
                cpu_threads=2, process_memory_budget_gib=24,
                dtype='float32 with inherited double routing',
                comparison_atol=2e-7, comparison_rtol=2e-4, gradient_relative_l2_max=2e-4,
                allowed_modes=['original', 'packed', 'checkpoint'],
                query_supervision_read=False, validation_labels_read=False, outer_test_read=False,
                optimizer_updates=0, performance_metrics=False,
                geometry_qualification_all_contexts=False,
                scientific_initialization_from_diagnostics_forbidden=True)
    write(HERE/'plan.json', plan)
    print('PREPARED', len(geometry), 'train-only geometries;', len(selected), 'per-query witnesses', flush=True)


def profile(args):
    plan = read(HERE/'plan.json')
    for path, digest in plan['sources'].items():
        assert sha(path) == digest, path
    entry = next(e for e in plan['selected'] if (e['dataset'], e['kind']) == (args.dataset, args.kind))
    out = HERE/'runs'/f'{args.dataset}_{args.kind}_{args.mode}_{args.queries}_{args.arm}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    # Bound this independent CPU diagnostic, never an existing experiment.
    virtual_kib = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmSize:')))
    limit = virtual_kib*1024 + int(plan['process_memory_budget_gib']*2**30)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    write(out/'started.json', dict(pid=__import__('os').getpid(), source_sha256=sha(HERE/'model.py'), entry_tag=entry['tag'],
                                   process_address_space_limit_bytes=limit, plan_sha256=sha(HERE/'plan.json')))
    banks = []
    for record in entry['banks']:
        assert sha(record['path']) == record['sha256']
        with np.load(record['path'], allow_pickle=False) as z:
            banks.append({k: torch.tensor(z[k], dtype=torch.long if np.issubdtype(z[k].dtype, np.integer) else torch.float32) for k in FIELDS})
    assert sha(entry['support_path']) == entry['support_sha256']
    with np.load(entry['support_path'], allow_pickle=False) as z:
        pair, label = z['train_pairs'].copy(), z['train_y'].copy()
    side = 0 if entry['kind'] == 'rna' else 1
    donors = np.unique(pair[:, side])
    assert donors.tolist() == entry['donor_ids']
    query = entry['query_ids'] if args.queries == 'all' else [entry['diagnostic_query_id']]
    assert not set(query) & set(donors.tolist())
    observed = np.zeros((len(donors), entry['candidate_count']), np.float64)
    positive = np.zeros_like(observed)
    rr, cc = np.searchsorted(donors, pair[:, side]), pair[:, 1-side]
    observed[rr, cc], positive[rr, cc] = 1., label
    assert int(observed.sum()) == len(pair) and int(positive.sum()) == int(label.sum())
    groups, _, authority = identities(args.dataset, args.kind)
    assert authority == entry['group_authority_sha256']
    dimensions = [(b['raw'].shape[1], b['node'].shape[1], b['edge'].shape[2]) for b in banks]
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(plan['cpu_threads'])
    cls = model.original.PairConditionedResponseField if args.mode == 'original' else model.PackedPairConditionedResponseField
    options = {} if args.mode == 'original' else dict(checkpoint_targets=args.mode == 'checkpoint')
    net = cls(dimensions, arm=args.arm, width=plan['width'], initial_gain=plan['initial_gain'], **options).float()
    parameters = list(net.named_parameters())
    torch.manual_seed(plan['seed'] + 1)
    projection = torch.randn(2, len(query), entry['candidate_count'], dtype=torch.float64) / np.sqrt(entry['candidate_count'])
    parent = torch.zeros_like(projection)
    before = {name: value.detach().clone() for name, value in parameters}
    # Include all raw/node/edge input gradients in the equivalence check.
    for bank in banks:
        for name in ('raw', 'node', 'edge'):
            bank[name].requires_grad_(True)
    forward_start = time.perf_counter()
    result = net(banks, torch.tensor(query), torch.tensor(donors), torch.tensor(observed), torch.tensor(positive), parent,
                 group_ids=groups, alias_authority_sha256=authority,
                 support_chunk=plan['support_chunk'], target_chunk=plan['target_chunk'])
    forward_seconds = time.perf_counter() - forward_start
    assert torch.isfinite(result).all()
    objective = (result * projection).sum() + .01 * result.square().mean()
    backward_start = time.perf_counter()
    objective.backward()
    backward_seconds = time.perf_counter() - backward_start
    arrays = dict(output=result.detach().numpy(), projection=projection.numpy())
    active, gradient_norm = [], {}
    for name, parameter in parameters:
        assert torch.equal(parameter, before[name]), name
        value = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
        assert torch.isfinite(value).all(), name
        arrays['parameter_gradient.' + name] = value.detach().numpy()
        active.append(parameter.grad is not None)
        gradient_norm[name] = float(value.double().norm())
    for side_index, bank in enumerate(banks):
        for name in ('raw', 'node', 'edge'):
            assert bank[name].grad is not None and torch.isfinite(bank[name].grad).all()
            arrays[f'input_gradient.{side_index}.{name}'] = bank[name].grad.numpy()
    np.savez_compressed(out/'diagnostic.npz', **arrays)
    report = dict(passed=True, mode=args.mode, arm=args.arm, queries=args.queries, query_count=len(query),
                  dataset=args.dataset, kind=args.kind, source_tag=entry['tag'], forward_seconds=forward_seconds,
                  backward_seconds=backward_seconds, wall_seconds=time.perf_counter()-started,
                  peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                  parameter_names=[name for name, _ in parameters], active_parameters=active,
                  parameter_elements=sum(p.numel() for _, p in parameters), gradient_norms=gradient_norm,
                  diagnostic_sha256=sha(out/'diagnostic.npz'), source_sha256=sha(HERE/'model.py'),
                  plan_sha256=sha(HERE/'plan.json'), support_pairs=len(pair), all_candidates=entry['candidate_count'],
                  all_donors=len(donors), query_supervision_read=False, validation_labels_read=False,
                  test_arrays_read=False, optimizer_updates=0, performance_gain_established=False)
    write(out/'result.json', report)
    print('RUNTIME_DIAGNOSTIC', args.dataset, args.kind, args.mode, args.queries, args.arm,
          'forward', round(forward_seconds, 3), 'backward', round(backward_seconds, 3),
          'peak_GiB', round(report['peak_rss_bytes']/2**30, 3), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--dataset', choices=('MiDrug', 'MDR', 'MDS'))
    parser.add_argument('--kind', choices=('rna', 'drug'))
    parser.add_argument('--mode', choices=('original', 'packed', 'checkpoint'))
    parser.add_argument('--queries', choices=('one', 'all'), default='one')
    parser.add_argument('--arm', choices=model.original.ARMS, default='pair_response_aligned')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        assert args.dataset and args.kind and args.mode
        try:
            with threadpool_limits(limits=2):
                profile(args)
        except Exception as error:
            out = HERE/'runs'/f'{args.dataset}_{args.kind}_{args.mode}_{args.queries}_{args.arm}'
            if out.exists() and not (out/'failure.json').exists():
                write(out/'failure.json', dict(error_type=type(error).__name__, error=str(error),
                                               peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                                               optimizer_updates=0, performance_gain_established=False))
            raise


if __name__ == '__main__':
    main()
