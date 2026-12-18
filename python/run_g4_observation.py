"""Isolate the heading held after the original SmallField endpoint acceptance."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np

from run_g4_joint import (BATCH, B_FOLDER, ROOT, confirm_sources, preflight,
                          provenance, read_json, write_json)
from run_g4_c import schedule
from verify_g4_joint import verify


RUNTIME = ROOT / "python/dual_target_control/g4_observation.py"


def freeze(parent, folder, routes):
    data = read_json(parent / "design.json")
    if "heading_rule" in data:
        raise ValueError("Expected a common SmallField joint design")
    confirm_sources(data)
    if data.get("observer_sources"):
        if routes or data["primary_observation"] != "hold_command_after_accepted_frame":
            raise ValueError("Cannot change the holdout schedule")
        for item in data["observer_sources"]:
            if provenance(ROOT/item["path"]) != item:
                raise ValueError("Observer changed since freezing")
    if (parent / "design.sha256").read_text("ascii") != provenance(parent / "design.json")["sha256"]:
        raise ValueError("Source campaign changed")
    if routes:
        data["routes"] = {route:data["routes"][route] for route in routes}
        data["catalog"] = {route:data["catalog"][route] for route in routes}
    folder.mkdir(parents=True, exist_ok=False)
    data["heading_rule"] = "hold_command_after_accepted_frame"
    data["inputs"].append(provenance(parent / "design.json"))
    data["sources"].extend([provenance(RUNTIME), provenance(Path(__file__).resolve())])
    for item in data["sources"]:
        dest = folder / "source" / item["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / item["path"]).read_bytes())
    write_json(folder / "design.json", data)
    (folder / "design.sha256").write_text(provenance(folder / "design.json")["sha256"], encoding="ascii")


def run(folder):
    from dual_target_control.g4_observation import HoldAcceptedHeading
    preflight(folder)
    spec = importlib.util.spec_from_file_location("obs_batch", BATCH/"run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.TimedRuntime = HoldAcceptedHeading
    study = read_json(folder/"design.json")
    if study.get("heading_rule") != "hold_command_after_accepted_frame":
        raise ValueError("Unexpected observation rule")
    receipt = folder/"campaign.json"
    digest = batch.digest(folder/"design.json")
    ledger = read_json(receipt) if receipt.exists() else dict(started=batch.now(), design_sha256=digest, results={})
    if ledger["design_sha256"] != digest:
        raise ValueError("Design changed since launch")
    gains = read_json(B_FOLDER/"response.json")["training"]["gains"]
    for key, route, task, arm in schedule(study):
        attempts = ledger["results"].setdefault(key, [])
        if attempts and attempts[-1]["run"]:
            continue
        ref = task["references"][arm]
        field = ref["plan"]["route"]["small_field"]
        cfg = batch.configuration(field["waypoints"], field["start"])
        if cfg["small_field"] != field or cfg["geometric_tracking"] != gains:
            raise ValueError("Flight and planning configuration differ")
        cfg["airsim"]["require_fresh"] = True
        cfg["settling_observation"] = study["observation"]
        for _ in range(2):
            row = dict(started=batch.now(), status="running", reference_duration_s=ref["duration_s"])
            attempts.append(row)
            batch.write(receipt, ledger)
            print("Starting", key, row["started"], flush=True)
            try:
                batch.fly(cfg, task["dynamics_model"], route, deepcopy(ref["plan"]), row)
            finally:
                row["finished"] = batch.now()
                batch.write(receipt, ledger)
            print(key, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
            if not row.get("runtime_closed") or (row.get("run") and not row.get("safe_landing")):
                raise RuntimeError("Unverified simulator release")
            if row.get("run"):
                break
        if not attempts[-1].get("run"):
            raise RuntimeError("No flight after two startup attempts")
    ledger.setdefault("finished", batch.now())
    batch.write(receipt, ledger)


def audit(folder):
    study = read_json(folder/"design.json")
    if study.get("heading_rule") != "hold_command_after_accepted_frame":
        raise ValueError("Unexpected observation rule")
    report = verify(folder)
    rows = {}
    for key, run in report["runs"].items():
        path = (ROOT / run["csv"]["path"]).parent
        trace = read_json(path/"trace.json")
        stamp = read_json(path/"summary.json")["metrics"]["accepted_frame_ns"]
        times = np.array([s["sim_timestamp_ns"] for s in trace["states"]])
        index = np.searchsorted(times, stamp)
        yaw = np.unwrap(np.deg2rad([c["yaw_command_deg"] for c in trace["commands"]]))
        change = float(np.ptp(yaw[index:]))
        if change > 1e-8 or len(yaw) != len(times) or times[index] != stamp:
            raise ValueError("Inconsistent observation command")
        rows[key] = dict(max_yaw_change_rad=change, extra_commands=int(len(yaw)-index-1))
    write_json(folder/"heading_check.json", dict(runs=rows, sources=study["sources"][-2:]))
    print("Verified post-acceptance heading in", len(rows), "runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fly", "audit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--routes", nargs="+")
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    destination = args.folder.resolve()
    if args.action == "freeze":
        if not args.parent:
            parser.error("Select a frozen parent batch")
        freeze(args.parent.resolve(), destination, args.routes)
    elif args.action == "fly":
        if not args.airsim:
            parser.error("Explicit --airsim is required")
        run(destination)
    else:
        audit(destination)
