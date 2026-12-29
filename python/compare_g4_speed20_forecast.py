"""Compare saved tracking forecasts with the same arm's AirSim trace. Read-only flights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import valid_speed_policy
from run_g4_small_field_360 import ARMS
from trajectory_research.closed_loop_model import ClosedLoop
from trajectory_research.g4_attitude import AttitudeForecast, AttitudeSettings
from trajectory_research.g4_guarded_planning import forecast_speed


def read(file):
    return json.loads(file.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(folder, historical19=False):
    design, book = [read(folder / name) for name in ("design.json", "campaign.json")]
    if digest(folder / "design.json") != book["design_sha256"]:
        raise ValueError("Design hash mismatch")
    rel, = [s for s in design["sources"] if Path(s).name == "response.json"]
    response_path = folder / "source" / rel
    if digest(response_path) != design["sources"][rel]:
        raise ValueError("Response file hash mismatch")
    model = read(response_path)
    if historical19 and "measured_speed_limit_mps" in model["rules"]:
        raise ValueError("Historical mode requires the pre-protocol 20 response")
    if not historical19 and not valid_speed_policy(model["rules"]):
        raise ValueError("Expected protocol 20")
    response = ClosedLoop(model["parameters"], model["training"]["gains"], model["rules"])
    forecasts = {n*3: AttitudeForecast(response, design["dynamics"], AttitudeSettings(dt=.003*n, substeps=n))
                 for n in ((7,) if historical19 else (6, 7, 8))}
    rows = []
    for key, row in book["results"].items():
        if not row.get("run") or row["status"] in ("running", "needs_reconciliation"):
            continue
        run = Path(row["run"])
        ref_file = Path(row["plan_file"])
        if digest(ref_file) != row["plan_sha256"]:
            raise ValueError(f"Changed reference {key}")
        ref = read(ref_file)
        if ref["plan"] != read(run / "live_manifest.json")["plan"]:
            raise ValueError(f"Changed execution {key}")
        trace_path = run / "trace.json"
        states = read(trace_path)["states"]
        velocity = [s["velocity_zup_mps"] for s in states]
        fault = run / "tracking_fault.json"
        if fault.is_file():
            velocity.append(read(fault)["velocity_zup_mps"])
        if not velocity:
            continue
        curve = decode_route(ref["plan"])
        peak = float(np.linalg.norm(velocity, axis=1).max())
        result = dict(key=key, arm=row["arm"], status=row["status"], trace_sha256=digest(trace_path),
                      reference_sha256=row["plan_sha256"], measured_peak_mps=peak,
                      forecast_saved_mps=ref.get("forecast_peak_speed_mps"))
        for ms, forecast in forecasts.items():
            events, state, _ = forecast.predict(curve, return_states=True)
            if historical19:
                if events != ref["predicted"]:
                    raise ValueError(f"Archived model mismatch {key}")
                predicted = float(np.linalg.norm(state[:, 3:6], axis=1).max())
            else:
                predicted = forecast_speed(state, curve.spec["small_field"])
            if not historical19 and ms == 21 and abs(predicted - ref["forecast_peak_speed_mps"]) > 1e-9:
                raise ValueError(f"Nominal forecast mismatch {key}")
            result[f"predicted_{ms}ms_mps"] = predicted
            result[f"measured_minus_{ms}ms_mps"] = peak - predicted
        rows.append(result)
    return rows


def summarize(rows):
    results = {}
    for arm in ARMS:
        used = [r for r in rows if r["arm"] == arm and r["status"] == "passed"]
        if not used:
            continue
        reports = results[arm] = dict(n=len(used), max_measured_mps=max(r["measured_peak_mps"] for r in used))
        for dt in (18, 21, 24):
            if f"measured_minus_{dt}ms_mps" not in used[0]:
                continue
            values = [r[f"measured_minus_{dt}ms_mps"] for r in used]
            reports[str(dt)] = dict(median=median(values), minimum=min(values), maximum=max(values))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical19", action="store_true", help="Audit the archived 21 ms model only")
    args = parser.parse_args()
    rows = compare(args.folder.resolve(), args.historical19)
    if not rows:
        raise ValueError("No completed traces")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "forecast_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(source=str(args.folder.resolve()), trace_count=len(rows), historical19=args.historical19,
                  maximum_underestimate_all_mps=max(r["measured_minus_21ms_mps"] for r in rows),
                  scope="Measured minus predicted tracking + observation peak speed (m/s). "
                        "All traces retained. Summaries use completed passes only.",
                  by_arm=summarize(rows))
    (args.output / "forecast_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(report["by_arm"])


if __name__ == "__main__":
    main()
