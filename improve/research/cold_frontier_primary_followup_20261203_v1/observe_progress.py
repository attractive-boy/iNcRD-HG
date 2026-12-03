"""Read the existing cold-start jobs and completed receipts without model imports."""
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
CYCLE = RESEARCH / "qemf_coldstart_20261128/robust_round/conditional_cycle_cold_preview_v1"
CANONICAL = RESEARCH / "qemf_coldstart_20261128/robust_round/weighted_prevalence_round/reports/complete"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def process(identity):
    root = Path("/proc") / str(identity["pid"])
    try:
        fields = (root / "stat").read_text().rpartition(")")[2].split()
        command = (root / "cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (FileNotFoundError, ProcessLookupError):
        return dict(pid=identity["pid"], present=False, live=False,
                    exit_code=None, note="Missing handle does not establish an exit code")
    matches = int(fields[19]) == int(identity["start_ticks"])
    if "command" in identity:
        matches = matches and command == identity["command"]
    return dict(pid=identity["pid"], present=True, identity_matches=matches,
                live=matches and fields[0] not in ("Z", "X"), state=fields[0],
                start_ticks=int(fields[19]), cpu_ticks=int(fields[11]) + int(fields[12]),
                exit_code=None)


def main():
    import csv

    state_path = CYCLE / "workflow_status.json"
    # Hash the exact state bytes that are parsed: the live controller replaces this file.
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    completed = state["completed"]
    tasks = [tuple(row["task"]) for row in completed]
    if len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate completed fit")
    checked = []
    for row in completed:
        kind, dataset, inner, arm = row["task"]
        path = CYCLE / "fits" / ("%s_%s_inner%d" % (kind, dataset, inner)) / arm / "receipt.json"
        receipt = read(path)
        if digest(path) != row["receipt_sha256"] or row["exit_code"] != 0:
            raise ValueError("Completed receipt or owned child exit changed")
        if receipt["task"] != row["task"] or receipt["epochs_run"] != 300:
            raise ValueError("Wrong fit task or incomplete epoch budget")
        if receipt["performance_contract_sha256"] != state["performance_contract_sha256"]:
            raise ValueError("Fit contract differs from controller contract")
        if receipt["validation_labels_read"] or receipt["test_arrays_read"]:
            raise ValueError("Training receipt reports held-out label access")
        for name in ("pid", "start_ticks"):
            if receipt["identity"][name] != row["identity"][name]:
                raise ValueError("Completed fit identity changed")
        observed = process(row["identity"])
        if observed["live"]:
            raise ValueError("A reported completed child is still live")
        checked.append(dict(task=row["task"], owned_child_exit_code=0,
                            receipt_sha256=row["receipt_sha256"]))
    live = [dict(task=row["task"], process=process(row["identity"]))
            for row in state["active"]]
    table = CANONICAL / "comparison_with_best_available.csv"
    canonical = read(CANONICAL / "verified_completion.json")
    if digest(table) != canonical["artifact_sha256"][str(table)]:
        raise ValueError("Canonical comparison bytes changed")
    with table.open() as stream:
        primary = [row for row in csv.DictReader(stream) if row["status"] == "primary"]
    best = sum(float(row["delta"]) >= -1e-12 for row in primary)
    if len(primary) != 72 or best != canonical["primary_point_estimates_meeting_strongest_comparator"]:
        raise ValueError("Canonical full comparison coverage changed")
    old = read(HERE / "progress.json") if (HERE / "progress.json").exists() else {}
    observation = dict(
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        previous_goal_turn_classification="verified_wait",
        current_turn_evidence="New primary-method reading and baseline-label-path audit; existing fits advance",
        controller=process(state["identity"]), controller_exit_code=None,
        workflow_state=state["state"], stage=state["stage"],
        state_sha256=hashlib.sha256(state_bytes).hexdigest(),
        complete_fits=len(completed), planned_fits=96, active=live,
        pending_fits=len(state["pending_tasks"]), failed_fits=state["failed"],
        prior_observation_complete_fits=old.get("complete_fits"),
        complete_fit_receipts_checked=checked,
        first_wave_inference_qualified=state["first_wave_inference_qualified"],
        validation_labels_unlocked=state["validation_labels_unlocked"],
        canonical_primary_comparisons=72, canonical_best_point_estimates=best,
        new_scientific_models_created=0, new_test_prediction_arrays_read=False,
        original_goal_achieved=False,
    )
    temporary = HERE / "progress.json.tmp"
    temporary.write_text(json.dumps(observation, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(HERE / "progress.json")
    print(json.dumps({key: observation[key] for key in (
        "observed_utc", "controller", "workflow_state", "stage", "complete_fits", "planned_fits",
        "pending_fits", "validation_labels_unlocked", "canonical_best_point_estimates",
        "original_goal_achieved")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
