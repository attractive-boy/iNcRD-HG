"""Read-only identity check of the frozen cycle inputs, without held-out labels."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CYCLE = ROOT/'qemf_coldstart_20261128/robust_round/conditional_cycle_cold_preview_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    destination = HERE/'cycle_identity_audit.json'
    assert not destination.exists(), 'Preserve this observation; do not replace frozen evidence'
    contract_path = CYCLE/'performance_contract_v1.json'
    contract = json.loads(contract_path.read_text())
    cross_path = ROOT/'drug_structure_crosswalk_20261129/crosswalk.json'
    cross = json.loads(cross_path.read_text())
    lookup = {(r['identifier'], r['original_smiles']): r['key'] for r in cross['records']}
    sources = {str(p): sha(p) for p in (Path(__file__), contract_path, cross_path)}
    rows = []
    for item in contract['inputs']:
        meta_path = ROOT/'mirna_baselines_20260928/data'/(item['dataset'] + '_entities.json')
        meta = json.loads(meta_path.read_text())
        groups = meta['sequences'] if item['kind'] == 'rna' else [lookup[v] for v in zip(meta['drug_ids'], meta['smiles'])]
        assert sha(item['training_path']) == item['training_sha256']
        assert sha(item['query_ids_path']) == item['query_ids_sha256']
        sources[str(meta_path)] = sha(meta_path)
        sources[item['training_path']] = item['training_sha256']
        sources[item['query_ids_path']] = item['query_ids_sha256']
        with np.load(item['training_path'], allow_pickle=False) as z:
            assert set(z.files) == {'train_pairs', 'train_y'}
            pairs, labels = z['train_pairs'].copy(), z['train_y'].copy()
        side = 0 if item['kind'] == 'rna' else 1
        queries = np.load(item['query_ids_path'], allow_pickle=False)
        donors = np.unique(pairs[:, side])
        assert queries.tolist() == item['validation_query_IDs_only']
        assert donors.tolist() == item['supervised_training_query_ids']
        assert not set(queries.tolist()) & set(donors.tolist())
        shared = {groups[q] for q in queries} & {groups[d] for d in donors}
        collisions = []
        for group in sorted(shared):
            query_ids = [int(q) for q in queries if groups[q] == group]
            donor_ids = [int(d) for d in donors if groups[d] == group]
            index = np.isin(pairs[:, side], donor_ids)
            collisions.append(dict(group_sha256=hashlib.sha256(group.encode()).hexdigest(), query_ids=query_ids,
                                   donor_ids=donor_ids, retained_training_pairs=int(index.sum()),
                                   retained_training_positive_pairs=int(labels[index].sum())))
        rows.append(dict(kind=item['kind'], dataset=item['dataset'], inner=item['inner'],
                         integer_ID_isolation_passed=True, supplied_canonical_content_isolation_passed=not shared,
                         group_definition='Exact sequence string' if side == 0 else 'Existing canonical drug crosswalk key',
                         colliding_groups=len(shared), collisions=collisions))
    report = dict(observed_utc=datetime.now(timezone.utc).isoformat(), inputs=len(rows),
                  integer_ID_isolation_passed=all(r['integer_ID_isolation_passed'] for r in rows),
                  content_isolation_failed_inputs=sum(not r['supplied_canonical_content_isolation_passed'] for r in rows),
                  rows=rows, sources=sources, validation_labels_read=False, test_arrays_read=False,
                  prediction_arrays_read=False, frozen_cycle_modified=False,
                  frozen_selection_gate_changed=False, numerical_results_removed=False,
                  interpretation='Frozen historical ID protocol is not uniformly sequence-isolated. Preserve the planned experiment; require a separate group-isolated adaptation for sequence-cold claims.',
                  complete_biological_alias_authority_established=False, performance_gain_established=False)
    with destination.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print('FROZEN_CYCLE_IDENTITY_CHECK', len(rows), 'ID-isolated inputs;', report['content_isolation_failed_inputs'],
          'inputs with exact content crossing train/query boundaries; no labels unlocked')


if __name__ == '__main__':
    main()
