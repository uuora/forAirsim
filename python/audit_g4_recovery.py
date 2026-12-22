"""Verify interrupted G4 replay history without rewriting any of the three ledgers."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_c import schedule
from verify_g4_joint import write_csv


def checked_path(item):
    # The continuation receipts use POSIX separators even on Windows.
    path = (ROOT/item["path"]).resolve()
    if not path.is_relative_to(ROOT) or provenance(path)["sha256"] != item["sha256"]:
        raise ValueError("Receipt changed: "+item["path"])
    return path


def recovery_chain(folder, design, ledger):
    digest = ledger["design_sha256"]
    missing, previous_ledgers, seen = [], [], set()
    while ledger.get("recovery"):
        receipt = checked_path(ledger["recovery"])
        if receipt.parent != folder or receipt in seen:
            raise ValueError("Invalid continuation chain")
        seen.add(receipt)
        recovery = read_json(receipt)
        last = checked_path(recovery["previous_ledger"])
        previous_ledgers.append(recovery["previous_ledger"])
        frozen = checked_path(recovery["frozen_design"])
        previous = read_json(last)
        if (last.parent != frozen.parent or previous["design_sha256"] != digest
                or recovery["frozen_design"]["sha256"] != digest
                or previous.get("recovery") != recovery.get("previous_recovery")):
            raise ValueError("Changed design or recovery history")
        key = recovery["interrupted_key"]
        kept = recovery["preserved_keys"]
        if (list(previous["results"]) != kept+[key]
                or list(ledger["results"])[:len(kept)] != kept
                or any(ledger["results"][k] != previous["results"][k] for k in kept)
                or previous["results"][key] != recovery["interrupted_attempt"]
                or previous["results"][key][-1]["status"] != "running"):
            raise ValueError("Copied records or interrupted item changed")
        directory = ROOT/recovery["interrupted_log"]
        for item in recovery["evidence"]:
            if checked_path(item).parent != directory:
                raise ValueError("Interrupted evidence has inconsistent directories")
        _, route, arm = key.split("/")
        manifest = read_json(directory/"live_manifest.json")
        if (manifest["plan"] != design["routes"][route]["references"][arm]["plan"]
                or (directory/"cleanup.json").is_file() or (directory/"summary.json").is_file()):
            raise ValueError("Recheck interrupted flight, reference or cleanup status changed")
        if any(Path(r["run"]).resolve() == directory.resolve() for h in ledger["results"].values()
               for r in h if r.get("run")):
            raise ValueError("Interrupted attempt counted as a completed run")
        missing.append(dict(key=key, interrupted_log=recovery["interrupted_log"],
                            carried=len(kept), unverified=recovery["unverified"],
                            receipt=provenance(receipt), replacement=ledger["results"][key][-1].get("run")))
        ledger, folder = previous, last.parent
    return missing[::-1], previous_ledgers[::-1]


def timing_details(folder, ledger, study):
    rows, starts = [], []
    seen = set()
    expected = [key for key, *_ in schedule(study)]
    if list(ledger["results"]) != expected:
        raise ValueError("Schedule order changed")
    for key in expected:
        history = ledger["results"][key]
        for entry in history[:-1]:
            if entry.get("run") or not entry["runtime_closed"]:
                raise ValueError("Unresolved earlier flight in scheduled ledger")
            starts.append(dict(key=key, error=entry.get("runtime_error"), status=entry["status"]))
        trial = history[-1]
        run = Path(trial["run"]).resolve()
        if run in seen or not trial.get("safe_landing") or not trial.get("runtime_closed"):
            raise ValueError("Missing or duplicate flight evidence")
        seen.add(run)
        cleanup = read_json(run/"cleanup.json")
        if not all(cleanup.get(k) is True for k in ("landed", "disarmed", "api_control_released")):
            raise ValueError("Missing release or landing")
        _, route, arm = key.split("/")
        ref = study["routes"][route]["references"][arm]
        if read_json(run/"live_manifest.json")["plan"] != ref["plan"]:
            raise ValueError("Flight and planned reference differ")
        prep = read_json(run/"preparation.json")["samples"][-1]["sim_timestamp_ns"]
        trace = read_json(run/"trace.json") if (run/"trace.json").is_file() else {}
        states = trace.get("states", [])
        fault = read_json(run/"tracking_fault.json") if (run/"tracking_fault.json").is_file() else None
        if not states and fault is None:
            raise ValueError("Cannot establish first tracking sample")
        first = (states[0] if states else fault)["sim_timestamp_ns"]
        gap = (first-prep)*1e-6
        stage = "passed" if trial["status"] == "passed" else "other"
        elapsed, fault_ms = None, None
        if fault is not None:
            elapsed = (fault["sim_timestamp_ns"]-first)*1e-9
            fault_ms = fault["sample_gap_s"]*1000.
            if fault_ms > 100.:
                stage = ("handoff" if not states else
                         "tracking" if elapsed <= ref["duration_s"] else "observation")
        if gap < 0. or (gap > 100.) != (stage == "handoff") or (stage == "passed") != (trial["status"]=="passed"):
            raise ValueError("Inconsistent timing fault")
        rows.append(dict(cohort=folder.name, key=key, status=trial["status"], stage=stage, handoff_ms=gap,
                         fault_ms=fault_ms, fault_time_s=elapsed, reference_s=ref["duration_s"],
                         run=str(run.relative_to(ROOT))))
    return rows, starts


def summarize(rows, starts):
    values = [x["handoff_ms"] for x in rows]
    return dict(executed=len(rows), preflight_retries=starts, outcomes=dict(Counter(x["status"] for x in rows)),
                by_stage=dict(Counter(x["stage"] for x in rows)),
                gap_ms=dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                            maximum=float(max(values)), above_100=sum(x>100. for x in values)))


def audit(folder, parent):
    design = read_json(folder/"design.json")
    original = read_json(parent/"design.json")
    ledger = read_json(folder/"campaign.json")
    if design["startup_replay"] != provenance(parent/"design.json"):
        raise ValueError("Unknown parent")
    for k in original.keys()-{"inputs", "sources"}:
        if design[k] != original[k]:
            raise ValueError("Replay changed "+k)
    incomplete, history = recovery_chain(folder, design, ledger)
    cohorts, records = {}, []
    for location, study in ((parent, original), (folder, design)):
        campaign = read_json(location/"campaign.json")
        report = read_json(location/"verified.json")
        if (not campaign.get("finished") or report["campaign"] != provenance(location/"campaign.json")
                or campaign["design_sha256"] != provenance(location/"design.json")["sha256"]
                or campaign["design_sha256"] != report["design_sha256"]):
            raise ValueError("Unfinished or unaudited batch")
        rows, starts = timing_details(location, campaign, study)
        if sum(x["status"] == "passed" for x in rows) != report["audited"]:
            raise ValueError("Audit coverage changed")
        records.extend(rows)
        cohorts[location.name] = dict(**summarize(rows, starts), reexits=report["reexits"],
                                      requested=report["requested"], verified=provenance(location/"verified.json"))
    switch = read_json(folder/"startup_check.json")
    replay = {x["key"]: x for x in records if x["cohort"] == folder.name}
    if (switch["campaign"] != provenance(folder/"campaign.json") or len(switch["rows"]) != len(replay)
            or any(abs(replay[x["key"]]["handoff_ms"] - x["gap_ms"])>1e-8 for x in switch["rows"])):
        raise ValueError("Switch audit disagrees")
    all_runs = [row["run"] for row in records] + [row["interrupted_log"] for row in incomplete]
    if len(set(all_runs)) != len(all_runs):
        raise ValueError("A flight appears in both cohorts or in an interrupted ledger")
    n = sum(len(attempts) for attempts in ledger["results"].values())
    report = dict(cohorts=cohorts, interrupted=incomplete, previous_ledgers=history,
                  replay_attempts_including_interruptions=n+len(incomplete), verifier=provenance(Path(__file__).resolve()))
    write_csv(folder/"timing.csv", records)
    write_json(folder/"recovery_audit.json", report)
    print({label: data["by_stage"] for label, data in cohorts.items()}, "incomplete", len(incomplete))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    audit(args.folder.resolve(), args.parent.resolve())
