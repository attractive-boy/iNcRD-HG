"""Run and lock final fusion selections before either new round reads tests."""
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

from final_fusion import HERE, all_jobs, hashes, neural, profile


def verified(job):
    kind, dataset, fold = job
    path = HERE / "validation" / f"{kind}_{dataset}_f{fold}_selection.json"
    chosen = json.loads(path.read_text())
    assert (chosen["kind"], chosen["dataset"], chosen["fold"]) == job
    assert chosen["code_sha256"] == hashes()
    assert chosen["validation_replay_verified"] and not chosen["test_labels_read"]
    for root, name in ((profile.HERE, "profile_selection"), (neural.HERE, "neural_selection")):
        source = root / "validation" / path.name
        source_lock = json.loads((root / "selection_lock.json").read_text())
        assert source_lock["selections"][path.name] == profile.digest(source) == chosen["source_sha256"][name]
    return path


def freeze():
    path = HERE / "selection_lock.json"
    assert not path.exists()
    assert not list((HERE / "results").glob("*.json"))
    assert not list((neural.HERE / "results").glob("*.json")), "Final fusion must be fixed before neural test outcomes are inspected."
    files = [verified(job) for job in all_jobs()]
    value = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), code_sha256=hashes(),
                 runner_sha256=profile.digest(__file__), protocol_sha256=profile.digest(HERE / "protocol.json"),
                 selections={file.name: profile.digest(file) for file in files},
                 profile_lock_sha256=profile.digest(profile.HERE / "selection_lock.json"),
                 neural_lock_sha256=profile.digest(neural.HERE / "selection_lock.json"),
                 final_and_neural_test_results_not_read=True, historical_profile_tests_known=True)
    profile.write_json(path, value)
    destination = HERE / "provenance" / "locked"
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("final_fusion.py", "run_final.py", "protocol.json", "selection_lock.json"):
        shutil.copy2(HERE / name, destination / name)
    shutil.copytree(HERE / "validation", destination / "validation")
    print(json.dumps(dict(locked=len(files), frozen_utc=value["frozen_utc"])), flush=True)


def verify_lock():
    value = json.loads((HERE / "selection_lock.json").read_text())
    assert value["code_sha256"] == hashes()
    assert value["runner_sha256"] == profile.digest(__file__)
    assert value["protocol_sha256"] == profile.digest(HERE / "protocol.json")
    for job in all_jobs():
        path = verified(job)
        assert profile.digest(path) == value["selections"][path.name]


def run(args):
    if args.phase == "select":
        assert not (HERE / "selection_lock.json").exists()
    else:
        verify_lock()
    pending = Queue()
    for job in all_jobs():
        if args.resume and args.phase == "select":
            try:
                verified(job)
                continue
            except (FileNotFoundError, KeyError, AssertionError):
                pass
        pending.put(job)
    journal = dict(phase=args.phase, code_sha256=hashes(), jobs=[])
    mutex = threading.Lock()
    journal_path = HERE / "logs" / f"{args.phase}_launcher.json"

    def worker():
        while True:
            try:
                kind, dataset, fold = pending.get_nowait()
            except Empty:
                return
            log = HERE / "logs" / f"{args.phase}_{kind}_{dataset}_f{fold}.log"
            command = [sys.executable, "-u", str(HERE / "final_fusion.py"), args.phase,
                       "--kind", kind, "--dataset", dataset, "--fold", str(fold)]
            start = time.monotonic()
            with log.open("w") as output:
                result = subprocess.run(command, cwd=str(HERE), stdout=output, stderr=subprocess.STDOUT)
            record = dict(kind=kind, dataset=dataset, fold=fold, exit_code=result.returncode,
                          seconds=time.monotonic() - start, log=str(log))
            with mutex:
                journal["jobs"].append(record)
                profile.write_json(journal_path, journal)
                print(json.dumps(record), flush=True)
                if result.returncode:
                    print(log.read_text()[-2500:], flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(worker) for _ in range(2)]:
            future.result()
    journal["finished_utc"] = datetime.now(timezone.utc).isoformat()
    profile.write_json(journal_path, journal)
    failures = sum(record["exit_code"] != 0 for record in journal["jobs"])
    print(json.dumps(dict(completed=len(journal["jobs"]), failures=failures)), flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "lock", "evaluate"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for folder in ("logs", "results", "validation"):
        (HERE / folder).mkdir(exist_ok=True)
    if args.phase == "lock":
        freeze()
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
