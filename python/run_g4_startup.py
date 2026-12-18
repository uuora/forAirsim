"""Paired G4 startup diagnosis on frozen plans that previously missed the first-frame deadline."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np

from dual_target_control.g4_startup import CompactStart, InstrumentedStart, PrecomputedStart
from run_g4_joint import BATCH, ROOT, preflight, provenance, read_json, write_json
from run_g4_c import schedule as full_schedule
from run_g4_observation import audit as audit_heading
from verify_g4_c import measure


def schedule(folder, parent, compact):
    preflight(parent)
    design = read_json(parent/"design.json")
    campaign = read_json(parent/"campaign.json")
    if (campaign["design_sha256"] != provenance(parent/"design.json")["sha256"] or
            not campaign.get("finished") or design.get("heading_rule") != "hold_command_after_accepted_frame"):
        raise ValueError("Expected a completed, unchanged G4 flight batch")
    requests = []
    for key, attempts in campaign["results"].items():
        row = attempts[-1]
        if row["status"] != "runtime_failed" or not row.get("run"):
            continue
        run = Path(row["run"])
        fault = read_json(run/"tracking_fault.json")
        if not row["safe_landing"] or fault["sample_gap_s"] <= .1:
            raise ValueError("Unexpected startup failure")
        requests.append(key)
    if not requests:
        raise ValueError("No startup exceptions")
    sources = [Path(__file__).resolve(), ROOT/"python/dual_target_control/g4_startup.py"]
    data = dict(compact=compact, parent=provenance(parent/"design.json"), campaign=provenance(parent/"campaign.json"),
                schedule=requests, sources=[provenance(p) for p in sources])
    if not folder.exists():
        folder.mkdir(parents=True)
        write_json(folder/"design.json", data)
        for path in sources:
            (folder/path.name).write_bytes(path.read_bytes())
    elif read_json(folder/"design.json") != data:
        raise ValueError("Diagnostic schedule or source changed")
    return design, requests


def replay_design(folder, parent):
    """Preserve the plan, arm order and failures, freeze the new startup code separately."""
    parent_path = parent/"design.json"
    previous = read_json(parent_path)
    if (previous.get("heading_rule") != "hold_command_after_accepted_frame"
            or previous.get("startup_replay") or not read_json(parent/"campaign.json").get("finished")):
        raise ValueError("Expected a completed original observation campaign")
    config = deepcopy(previous)
    config["startup_replay"] = provenance(parent_path)
    config["inputs"].extend([provenance(parent_path), provenance(parent/"campaign.json")])
    config["sources"].extend([provenance(Path(__file__).resolve()),
                              provenance(ROOT/"python/dual_target_control/g4_startup.py")])
    if folder.exists():
        if read_json(folder/"design.json") != config:
            raise ValueError("Frozen startup replay changed")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for item in config["sources"]:
            source = ROOT/item["path"]
            if provenance(source) != item:
                raise ValueError("Original sources changed")
            dest = folder/"source"/item["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes())
        write_json(folder/"design.json", config)
        (folder/"design.sha256").write_text(provenance(folder/"design.json")["sha256"], encoding="ascii")
    preflight(folder)
    return config, [key for key, *_ in full_schedule(config)]


def fly(folder, parent, compact=False, replay=False):
    design, requests = replay_design(folder, parent) if replay else schedule(folder, parent, compact)
    spec = importlib.util.spec_from_file_location("startup_batch", BATCH/"run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    file = folder/"campaign.json"
    digest = batch.digest(folder/"design.json")
    record = read_json(file) if file.exists() else dict(started=batch.now(), design_sha256=digest, results={})
    if record["design_sha256"] != digest:
        raise ValueError("Campaign design mismatch")
    for history in record["results"].values():
        if any(not r.get("runtime_closed") or (r.get("run") and not r.get("safe_landing")) for r in history):
            raise RuntimeError("Unresolved prior attempt")
    for i,key in enumerate(requests):
        _, route, arm = key.split("/")
        task = design["routes"][route]
        ref = task["references"][arm]
        field = ref["plan"]["route"]["small_field"]
        config = batch.configuration(field["waypoints"], field["start"])
        if config["small_field"] != field:
            raise ValueError("Different launch field")
        config["airsim"]["require_fresh"] = True
        config["settling_observation"] = design["observation"]
        order = ([("cached", PrecomputedStart), ("compact", CompactStart)] if compact else
                 [("normal", InstrumentedStart), ("cached", PrecomputedStart)])
        if replay:
            order = [("compact", CompactStart)]
        for label, runtime in order[::-1] if i%2 else order:
            name = key if replay else key+"/"+label
            history = record["results"].setdefault(name, [])
            if history and history[-1].get("run"):
                continue
            for _ in range(2):
                row = dict(status="running", started=batch.now(), reference_duration_s=ref["duration_s"])
                history.append(row)
                batch.write(file, record)

                class Timed(runtime):
                    additional_source_paths = runtime.additional_source_paths + [Path(__file__).resolve()]

                    def wait_closed(self, timeout=None):
                        result = super().wait_closed(timeout)
                        row["transition"] = getattr(self, "transition", {})
                        return result

                batch.TimedRuntime = Timed
                try:
                    batch.fly(config, task["dynamics_model"], route, deepcopy(ref["plan"]), row)
                finally:
                    row["finished"] = batch.now()
                    batch.write(file, record)
                print(name, row["status"], flush=True)
                if not row.get("runtime_closed") or (row.get("run") and not row["safe_landing"]):
                    raise RuntimeError("Simulator release not confirmed")
                if row.get("run"):
                    break
            if not history[-1].get("run"):
                raise RuntimeError("Two startup attempts failed")
    record["finished"] = batch.now()
    batch.write(file, record)


def audit(folder, parent):
    design = read_json(parent/"design.json")
    campaign = read_json(folder/"campaign.json")
    study = read_json(folder/"design.json")
    replay = "startup_replay" in study
    source = study.get("startup_replay") if replay else study["parent"]
    if not campaign.get("finished") or source != provenance(parent/"design.json"):
        raise ValueError("Unfinished or changed experiment")
    rows, seen = [], set()
    if replay:
        audit_heading(folder)
        labels = ("compact",)
        keys = [key for key, *_ in full_schedule(design)]
    else:
        labels = ("cached", "compact") if study.get("compact") else ("normal", "cached")
        keys = study["schedule"]
    for key in keys:
        _, route, arm = key.split("/")
        ref = design["routes"][route]["references"][arm]
        for label in labels:
            row = campaign["results"][key if replay else key+"/"+label][-1]
            run = Path(row["run"])
            if run in seen or not row["safe_landing"] or not row["runtime_closed"]:
                raise ValueError("Invalid diagnostic run")
            seen.add(run)
            timing = row["transition"]
            prep = read_json(run/"preparation.json")["samples"][-1]
            if prep["sim_timestamp_ns"] != timing["last_stamp_ns"]:
                raise ValueError("Wrong final preparation sample")
            if row["status"] == "passed":
                if not replay:
                    measure(run, ref, row)
                stamp = read_json(run/"trace.json")["states"][0]["sim_timestamp_ns"]
            else:
                trace = read_json(run/"trace.json") if (run/"trace.json").exists() else {}
                states = trace.get("states", [])
                stamp = (states[0] if states else read_json(run/"tracking_fault.json"))["sim_timestamp_ns"]
            if (stamp != timing["first_stamp_ns"] or timing["cached"] != (label != "normal")
                    or bool(timing["cache_hits"]) != (label != "normal")
                    or label == "compact" and not timing.get("snapshot_reads")):
                raise ValueError("Preview or first-frame mismatch")
            gap = (stamp - timing["last_stamp_ns"])*1e-6
            rows.append(dict(key=key, mode=label, status=row["status"], gap_ms=gap, exceeded=gap>100.,
                             post_settle_ms=1000.*(timing["after_start_s"]-timing["settled_s"]),
                             run=str(run)))
    stats = {}
    for label in labels:
        subset = [x for x in rows if x["mode"] == label]
        stats[label] = dict(n=len(subset), passed=sum(x["status"]=="passed" for x in subset),
                            exceeded=sum(x["exceeded"] for x in subset),
                            **{k:float(np.median([x[k] for x in subset])) for k in ("gap_ms","post_settle_ms")})
    print(stats)
    filename = "startup_check.json" if replay else "verified.json"
    write_json(folder/filename, dict(stats=stats, rows=rows, campaign=provenance(folder/"campaign.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fly", "audit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--airsim", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Repeat the full frozen campaign with compact startup")
    args = parser.parse_args()
    if args.action == "fly" and not args.airsim:
        parser.error("Explicit --airsim is required")
    if args.action == "fly":
        fly(args.folder.resolve(), args.parent.resolve(), args.compact, args.replay)
    else:
        audit(args.folder.resolve(), args.parent.resolve())
