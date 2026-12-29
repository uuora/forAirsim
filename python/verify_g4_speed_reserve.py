"""Verify the common export guard using the prior complete offline sweep.

Recompute each affected trajectory. Unaffected rows are forecast evidence
from the saved screen, never substituted for the formal flight or its plan.
"""
import argparse
import hashlib
import json
from pathlib import Path

from run_g4_speed20_offline_sweep import (DEFAULT_RESPONSE, ROOT, batch_module, build_plans,
                                         configuration, inputs, load_model, plan_reference, read, write)
from trajectory_research.speed_reserve import INTERVALS_MS, RESERVE_MPS, TARGET_MPS


def peaks(row):
    return {"21": row["forecast_peak_speed_mps"],
            **{str(ms): row["stress"][str(ms)]["peak_mps"] for ms in INTERVALS_MS if ms != 21}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary_file = args.source / "summary.json"
    previous = read(summary_file)
    if (not previous["finished"] or previous["completed"] != previous["planned"] or
            len(previous["records"]) != 360 or previous["protocol"] != "20-offline-abc"):
        raise ValueError("Expected the complete 360-slot pre-reserve screen")
    source = read(args.source / "offline_design.json")
    for name, digest in source["sources"].items():
        if Path(name).name not in ("improved_toppquad.py", "run_g4_small_field_360.py"):
            raw = (ROOT/name).read_bytes()
            if Path(name).name == "toppquad.py" and hashlib.sha256(raw).hexdigest() != digest:
                # Only two additional fields in the returned receipt. The
                # original solver and optimization inputs must be identical.
                extra = b'                       q_wxyz=result["q"].tolist(), w_phase=result["w"].tolist(),'
                raw = b"".join(line for line in raw.splitlines(keepends=True) if line.rstrip() != extra)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Changed numerical input {name}")
    routes, model = inputs(batch_module())
    response = load_model(DEFAULT_RESPONSE)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = dict(source=str(summary_file.resolve()), sha256=hashlib.sha256(summary_file.read_bytes()).hexdigest(),
                  reserve_mps=RESERVE_MPS, target_mps=TARGET_MPS, changed={}, failed={}, unchanged=0)
    worst = 0.
    geometries = {}
    for key, row in previous["records"].items():
        if row["status"] != "ready":
            record["failed"][key] = row.get("error")
            continue
        prior = peaks(row)
        peak = max(prior.values())
        if peak <= TARGET_MPS:
            record["unchanged"] += 1
            worst = max(worst, peak)
            continue
        name, method, arm = key.split("/")
        if name not in geometries:
            route = routes[name]
            cfg = configuration([*route["waypoints"], route["goal"]])
            geometries[name] = build_plans(cfg["small_field"], name, route["seed"], require_feasible=False)
        base = geometries[name][method]
        result = plan_reference(base, arm, model, response)
        write(output / name / f"{method}-{arm}.json", result)
        if result["status"] != "ready":
            record["failed"][key] = result.get("error")
            continue
        guard = result["speed_reserve"]
        first = guard["history"][0]
        if (abs(first["duration_s"]-row["duration_s"]) > 1e-7 or
                any(abs(first["peaks_mps"][k]-prior[k]) > 1e-7 for k in prior)):
            raise ValueError(f"Initial trajectory mismatch {key}")
        if abs(result["duration_s"]-row["duration_s"]*guard["scale"]) > 1e-7:
            raise ValueError(f"Invalid time scaling {key}")
        if not result["checks"]["passed"] or guard["worst_mps"] > TARGET_MPS:
            raise ValueError(f"Unsafe export {key}")
        worst = max(worst, guard["worst_mps"])
        record["changed"][key] = guard
        print(key, "factor", guard["scale"], "after", guard["worst_mps"], flush=True)
    record["worst_final_forecast_mps"] = worst
    write(output/"verified.json", record)
    print("unchanged", record["unchanged"], "stretched", len(record["changed"]),
          "failed", len(record["failed"]), "max m/s", worst)


if __name__ == "__main__":
    main()
