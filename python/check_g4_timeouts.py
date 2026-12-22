"""Verify rejected AirSim timestamps against the preceding accepted state stream."""
import argparse
import json
from pathlib import Path
import re

from check_g4_tables import checked_number, key_of, read, read_rows, require, sha256


def diagnostics(row, stamps, fault):
    """The rejected frame is absent from states.csv. Work only in integer simulation time."""
    require(len(stamps)==int(row["samples"]) and len(stamps)>=2 and all(type(t) is int for t in stamps),
            "Incomplete accepted timestamp series")
    intervals = [b-a for a,b in zip(stamps,stamps[1:])]
    require(min(intervals)>0 and max(intervals)<=100_000_000, "Invalid accepted interval")
    rejected = fault["sim_timestamp_ns"]
    require(type(rejected) is int and rejected-stamps[-1]>100_000_000, "Invalid timeout interval")
    gap_ms = (rejected-stamps[-1])*1e-6
    elapsed = (rejected-stamps[0])*1e-9
    checked_number(row["fault_ms"],gap_ms,"Timeout gap")
    checked_number(row["fault_time_s"],elapsed,"Timeout timestamp")
    require(round(fault["sample_gap_s"]*1e9)==rejected-stamps[-1], "Rejected frame gap changed")
    stage = "tracking" if elapsed<=float(row["reference_s"]) else "observation"
    require(row["stage"]==stage and row["status"]=="tracking_failed"
            and fault["reason"]==f"实测状态采样间隔异常 {gap_ms/1000.:.6f} s",
            "Inconsistent timeout classification")
    return dict(key=row["key"],stage=stage,accepted=len(stamps),last_accepted_gap_ms=intervals[-1]*1e-6,
                max_accepted_gap_ms=max(intervals)*1e-6,fault_gap_ms=gap_ms,fault_time_s=elapsed,
                reference_end_s=float(row["reference_s"]),max_poll_lock_ms=float(row["poll_lock_ms"]))


def check_timeouts(folder, *, export=False, verify_logs=False):
    runs = {key_of(row):row for row in read_rows(folder/"runs.csv")}
    selected = [row for row in read_rows(folder/"timing.csv") if row["stage"] in ("tracking","observation")]
    target = folder/"timeouts"
    if export and selected:
        target.mkdir(exist_ok=True)
    expected_files, result = set(), []
    for row in selected:
        key = row["key"]
        require(re.fullmatch(r"[0-9]+/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",key)
                and re.fullmatch(r"logs/dual_target_airsim_[0-9_]+",row["run"])
                and row["run"]==runs[key]["run"], "Unknown timeout source")
        basename = key.replace("/","_")
        original = Path(__file__).resolve().parents[1]/row["run"]
        file = target/(basename+".json")
        data = target/(basename+"_timestamps.json")
        expected_files.update((file.name,data.name))
        if export or verify_logs:
            states, fault = original/"states.csv",original/"tracking_fault.json"
            require(sha256(states)==row["states_sha256"] and sha256(fault)==row["tracking_fault_sha256"],
                    "Raw timeout record changed")
            stamps = [int(r["sim_timestamp_ns"]) for r in read_rows(states)]
            diagnostics(row,stamps,read(fault))
            if export:
                file.write_bytes(fault.read_bytes())
                data.write_text(json.dumps(stamps)+"\n",encoding="ascii")
            require(stamps==read(data),"Extracted timestamps disagree with original states")
        require(sha256(file)==row["tracking_fault_sha256"],"Changed timeout receipt")
        fault = read(file)
        require(runs[key]["error"]==fault["reason"],"Failure reason changed")
        result.append(diagnostics(row,read(data),fault))
    require({f.name for f in target.glob("*.json")}==expected_files,"Unexpected timeout files")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--export",action="store_true",help="Extract receipts from original logs")
    parser.add_argument("--verify-logs",action="store_true",help="Also check local states.csv from each failure")
    args = parser.parse_args()
    print(json.dumps({f.name:check_timeouts(f,export=args.export,verify_logs=args.verify_logs)
                      for f in args.folders},indent=2))
