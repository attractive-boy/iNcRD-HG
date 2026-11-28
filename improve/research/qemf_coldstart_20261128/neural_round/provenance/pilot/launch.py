"""Two independent GPU workers, with an immutable validation-selection lock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from queue import Empty, Queue
import shutil
import subprocess
import sys
import threading
import time

from neural_cold import HERE, code_hashes, digest, write_json


def jobs(folds):
    return [(kind, dataset, fold) for kind in ("rna", "drug")
            for dataset in ("MiDrug", "MDR", "MDS") for fold in folds]


def selected(job):
    kind, dataset, fold = job
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    value = json.loads(path.read_text())
    assert (value["kind"], value["dataset"], value["fold"]) == job
    assert value["code_sha256"] == code_hashes()
    assert value["epochs"] == 200 and value["validation_replay_verified"]
    assert not value["test_labels_read"]
    assert len(value["masked_context_audit"]) == 5
    assert all(context["masked_target_degree"] == 0 for context in value["masked_context_audit"])
    for record in value["selected"].values():
        recipe = record["recipe"]
        if recipe["beta"]:
            assert digest(HERE / recipe["checkpoint"]) == recipe["checkpoint_sha256"]
    return path


def lock():
    path = HERE / "selection_lock.json"
    assert not path.exists()
    assert not list((HERE / "results").glob("*.json"))
    files = [selected(job) for job in jobs(range(5))]
    value = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), code_sha256=code_hashes(),
                 protocol_sha256=digest(HERE / "protocol.json"), runner_sha256=digest(__file__),
                 selections={file.name: digest(file) for file in files},
                 classification_selection="validation AUC", rna_ranking_selection="validation NDCG@10",
                 drug_primary_ranking_selection="validation AUC", drug_secondary_ranking_selection="validation NDCG@30",
                 same_historical_test_folds_previously_observed=True)
    write_json(path, value)
    destination = HERE / "provenance" / "locked"
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("neural_cold.py", "launch.py", "protocol.json", "selection_lock.json"):
        shutil.copy2(HERE / name, destination / name)
    shutil.copytree(HERE / "validation", destination / "validation")
    print(json.dumps(dict(locked=len(files), frozen_utc=value["frozen_utc"])), flush=True)


def verify_lock():
    value = json.loads((HERE / "selection_lock.json").read_text())
    assert value["code_sha256"] == code_hashes()
    assert value["protocol_sha256"] == digest(HERE / "protocol.json")
    assert value["runner_sha256"] == digest(__file__)
    for job in jobs(range(5)):
        path = selected(job)
        assert value["selections"][path.name] == digest(path)


def run(args):
    if args.phase == "select":
        assert not (HERE / "selection_lock.json").exists()
    else:
        verify_lock()
    pending = Queue()
    for job in jobs(args.folds):
        if args.resume and args.phase == "select":
            try:
                selected(job)
                continue
            except (FileNotFoundError, KeyError, AssertionError):
                pass
        pending.put(job)
    journal = dict(phase=args.phase, code_sha256=code_hashes(), jobs=[])
    mutex = threading.Lock()
    journal_path = HERE / "logs" / f"{args.label}_{args.phase}_launcher.json"

    def worker(device):
        while True:
            try:
                kind, dataset, fold = pending.get_nowait()
            except Empty:
                return
            log = HERE / "logs" / f"{args.label}_{args.phase}_{kind}_{dataset}_f{fold}.log"
            command = [sys.executable, "-u", str(HERE / "neural_cold.py"), args.phase,
                       "--kind", kind, "--dataset", dataset, "--fold", str(fold), "--device", device]
            start = time.monotonic()
            with log.open("w") as output:
                result = subprocess.run(command, cwd=str(HERE), stdout=output, stderr=subprocess.STDOUT)
            row = dict(kind=kind, dataset=dataset, fold=fold, device=device,
                       exit_code=result.returncode, seconds=time.monotonic() - start, log=str(log))
            with mutex:
                journal["jobs"].append(row)
                write_json(journal_path, journal)
                print(json.dumps(row), flush=True)
                if result.returncode:
                    print(log.read_text()[-2500:], flush=True)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        for future in [pool.submit(worker, device) for device in args.devices]:
            future.result()
    journal["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(journal_path, journal)
    failures = sum(row["exit_code"] != 0 for row in journal["jobs"])
    print(json.dumps(dict(completed=len(journal["jobs"]), failures=failures)), flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "lock", "evaluate"))
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--label", default="full")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert len(set(args.devices)) == len(args.devices)
    for folder in ("logs", "cache", "validation", "results", "fits"):
        (HERE / folder).mkdir(exist_ok=True)
    if args.phase == "lock":
        lock()
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
