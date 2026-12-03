"""Own new CPU diagnostics and actual subprocess exits, never scientific fits."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    assert not (HERE/'controller_started.json').exists(), 'Do not restart diagnostic ownership'
    started = dict(pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(),
                   controller_sha256=sha(__file__), plan_sha256=sha(HERE/'plan.json'),
                   compare_sha256=sha(HERE/'compare.py'))
    write(HERE/'controller_started.json', started)
    logs = HERE/'logs'
    logs.mkdir(exist_ok=False)
    cases = [(ds, kind, 'pair_response_aligned') for ds in ('MiDrug', 'MDR', 'MDS') for kind in ('rna', 'drug')]
    cases += [('MDS', 'rna', arm) for arm in ('pair_structural_aligned', 'shared_response_aligned', 'pair_response_broadcast')]
    tasks = []
    preserved = []
    for ds, kind, arm in cases:
        for mode in ('original', 'packed', 'checkpoint'):
            directory = HERE/'runs'/f'{ds}_{kind}_{mode}_one_{arm}'
            if directory.exists():
                result = json.loads((directory/'result.json').read_text())
                assert result['passed'] and sha(directory/'diagnostic.npz') == result['diagnostic_sha256']
                preserved.append(dict(dataset=ds, kind=kind, mode=mode, arm=arm, result_sha256=sha(directory/'result.json')))
            else:
                tasks.append((ds, kind, mode, arm))
    state = dict(started=started, state='running', completed=[], preserved=preserved, active=None,
                 pending=[list(t) for t in tasks], optimizer_updates=0, science_fits=0, performance_metrics=False)
    write(HERE/'controller_status.json', state)
    environment = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    for ds, kind, mode, arm in tasks:
        task = [ds, kind, mode, arm]
        log = logs/('_'.join(task) + '.log')
        with log.open('x') as output:
            child = subprocess.Popen([sys.executable, '-u', 'profile.py', '--dataset', ds, '--kind', kind,
                                      '--mode', mode, '--arm', arm], cwd=HERE, env=environment,
                                     stdout=output, stderr=subprocess.STDOUT)
            fields = Path(f'/proc/{child.pid}/stat').read_text().rpartition(')')[2].split()
            identity = dict(pid=child.pid, start_ticks=int(fields[19]))
            state['active'] = dict(task=task, identity=identity, log=str(log))
            state['pending'].pop(0)
            write(HERE/'controller_status.json', state)
            print('DIAGNOSTIC_START', task, identity, flush=True)
            returncode = child.wait()
        directory = HERE/'runs'/f'{ds}_{kind}_{mode}_one_{arm}'
        row = dict(task=task, identity=identity, exit_code=returncode, log=str(log))
        if returncode == 0:
            result = json.loads((directory/'result.json').read_text())
            assert result['passed'] and sha(directory/'diagnostic.npz') == result['diagnostic_sha256']
            row['result_sha256'] = sha(directory/'result.json')
        state['completed'].append(row)
        state['active'] = None
        if returncode:
            state['state'] = 'failed'
            write(HERE/'controller_status.json', state)
            raise RuntimeError(f'New diagnostic {task} failed with actual exit {returncode}; no retry')
        write(HERE/'controller_status.json', state)
        print('DIAGNOSTIC_EXIT', task, returncode, flush=True)
    for ds, kind, arm in cases:
        comparison = HERE/f'comparison_{ds}_{kind}_{arm}.json'
        if not comparison.exists():
            subprocess.run([sys.executable, 'compare.py', '--dataset', ds, '--kind', kind, '--arm', arm],
                           cwd=HERE, env=environment, check=True)
        assert json.loads(comparison.read_text())['passed']
    state['state'] = 'complete'
    state['comparison_hashes'] = {str(HERE/f'comparison_{ds}_{kind}_{arm}.json'):
                                  sha(HERE/f'comparison_{ds}_{kind}_{arm}.json') for ds, kind, arm in cases}
    state['completed_utc'] = datetime.now(timezone.utc).isoformat()
    write(HERE/'controller_status.json', state)
    print('ALL_NEW_REAL_INPUT_DIAGNOSTICS_COMPLETE', len(state['completed']), 'new subprocess exits', flush=True)


if __name__ == '__main__':
    main()
