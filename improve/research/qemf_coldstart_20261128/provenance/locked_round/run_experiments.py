"""Run validation, freeze all selections, then evaluate in a separate phase."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import threading
import time

from profile_transfer import HERE, checkpoint_hashes, digest, implementation_hashes, write_json


def all_jobs(kinds=("rna", "drug"), datasets=("MiDrug", "MDR", "MDS"), folds=range(5)):
    return [(kind, dataset, fold) for kind in kinds for dataset in datasets for fold in folds]


def selection_path(job):
    kind, dataset, fold = job
    return HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"


def verified_selection(job):
    path = selection_path(job)
    chosen = json.loads(path.read_text())
    assert (chosen["kind"], chosen["dataset"], chosen["fold"]) == job
    assert chosen["implementation_sha256"] == implementation_hashes()
    assert chosen["expert_checkpoint_sha256"] == checkpoint_hashes(*job)
    assert not chosen["test_labels_read"]
    assert chosen["selected_validation_replay_verified"]
    return path


def freeze():
    lock_path = HERE / "selection_lock.json"
    assert not lock_path.exists(), "An immutable selection lock already exists."
    paths = [verified_selection(job) for job in all_jobs()]
    # The first test-label read in this research run must happen after this lock.
    assert not list((HERE / "results").glob("*.json")), "Test outputs already exist; preserve this round and start a new research round."
    lock = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                implementation_sha256=implementation_hashes(),
                protocol_sha256=digest(HERE / "protocol.json"),
                runner_sha256=digest(__file__),
                selections={path.name: digest(path) for path in paths},
                classification_selection="validation AUC",
                rna_ranking_selection="validation NDCG@10",
                drug_ranking_selection="validation AUC",
                new_test_labels_read_before_lock=False)
    destination = HERE / "provenance" / "locked_round"
    destination.mkdir(exist_ok=False)
    for name in ("profile_transfer.py", "entity_masking.py", "run_experiments.py", "protocol.json"):
        shutil.copy2(HERE / name, destination / name)
    shutil.copytree(HERE / "validation", destination / "validation")
    write_json(lock_path, lock)
    shutil.copy2(lock_path, destination / lock_path.name)
    print(json.dumps(dict(locked=len(paths), frozen_utc=lock["frozen_utc"])), flush=True)


def verify_lock():
    lock = json.loads((HERE / "selection_lock.json").read_text())
    assert lock["implementation_sha256"] == implementation_hashes()
    assert lock["protocol_sha256"] == digest(HERE / "protocol.json")
    assert lock["runner_sha256"] == digest(__file__)
    assert len(lock["selections"]) == 30
    for job in all_jobs():
        path = verified_selection(job)
        assert digest(path) == lock["selections"][path.name]
    return lock


def run(args):
    if args.phase == "validation":
        assert not (HERE / "selection_lock.json").exists(), "Locked selections must not be overwritten."
    else:
        verify_lock()
    pending = Queue()
    for job in all_jobs(args.kinds, args.datasets, args.folds):
        if args.resume:
            try:
                chosen = verified_selection(job)
                if args.phase == "validation":
                    continue
                kind, dataset, fold = job
                result = json.loads((HERE / "results" / f"{kind}_{dataset}_f{fold}.json").read_text())
                if result["selection_sha256"] == digest(chosen) and result["implementation_sha256"] == implementation_hashes():
                    continue
            except (AssertionError, FileNotFoundError, KeyError):
                pass
        pending.put(job)
    journal = dict(phase=args.phase, started_utc=datetime.now(timezone.utc).isoformat(),
                   implementation_sha256=implementation_hashes(), jobs=[])
    mutex = threading.Lock()
    journal_path = HERE / "logs" / f"{args.label}_{args.phase}_launcher.json"

    def worker(device):
        while True:
            try:
                job = pending.get_nowait()
            except Empty:
                return
            kind, dataset, fold = job
            path = HERE / "logs" / f"{args.label}_{args.phase}_{kind}_{dataset}_f{fold}.log"
            command = [sys.executable, "-u", str(HERE / "profile_transfer.py"), "--kind", kind,
                       "--dataset", dataset, "--folds", str(fold), "--device", device]
            if args.phase == "evaluate":
                command.append("--evaluate")
            started = time.monotonic()
            with path.open("w") as output:
                result = subprocess.run(command, cwd=str(HERE), stdout=output, stderr=subprocess.STDOUT)
            record = dict(kind=kind, dataset=dataset, fold=fold, device=device,
                          exit_code=result.returncode, seconds=time.monotonic() - started, log=str(path))
            with mutex:
                journal["jobs"].append(record)
                write_json(journal_path, journal)
                print(json.dumps(record), flush=True)
                if result.returncode:
                    print(path.read_text()[-2500:], flush=True)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures = [pool.submit(worker, device) for device in args.devices]
        for future in futures:
            future.result()
    journal["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(journal_path, journal)
    failures = sum(record["exit_code"] != 0 for record in journal["jobs"])
    print(json.dumps(dict(completed=len(journal["jobs"]), failures=failures)), flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "lock", "evaluate"))
    parser.add_argument("--kinds", choices=("rna", "drug"), nargs="+", default=["rna", "drug"])
    parser.add_argument("--datasets", choices=("MiDrug", "MDR", "MDS"), nargs="+", default=["MiDrug", "MDR", "MDS"])
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--label", default="round3")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert len(set(args.devices)) == len(args.devices), "Each worker needs a distinct device."
    for folder in ("cache", "validation", "results", "logs"):
        (HERE / folder).mkdir(exist_ok=True)
    if args.phase == "lock":
        freeze()
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
