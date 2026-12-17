"""Read-only replay of the G4-B experiment from the frozen plans and flight CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g3_retiming import provenance, read_json, write_json


def from_csv(run, reference):
    plan = read_json(run / "config.json")["curve_experiment"]["plan"]
    if plan["timed_segments"] != reference["plan"]["timed_segments"]:
        raise ValueError(f"Plan differs from frozen reference in {run}")
    curve = decode_route(plan)
    if abs(curve.duration_s - reference["duration_s"]) > 1e-8:
        raise ValueError(f"Execution duration differs from design in {run}")
    path = run / "states.csv"
    raw = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig")
    t = raw["t_s"]
    if (t[0] != 0 or not t[-2] < curve.duration_s <= t[-1] + 1e-9
            or np.min(np.diff(t)) <= 0. or np.max(np.diff(t)) > .1 + 1e-9):
        raise ValueError(f"Invalid time range in {run}")
    p = np.column_stack([raw[k] for k in ("px", "py", "pz")])
    v = np.column_stack([raw[k] for k in ("vx", "vy", "vz")])
    elapsed = np.minimum(t, curve.duration_s)
    e = p - curve.sample(elapsed)
    tangent = curve.sample(elapsed, 1)
    tangent[t > curve.duration_s] = 0.
    speed = np.linalg.norm(tangent, axis=1)
    keep = speed > .20
    unit = tangent[keep] / speed[keep, None]
    normal_error = e[keep] - (e[keep] * unit).sum(axis=1, keepdims=True) * unit
    return dict(p95_m=float(np.quantile(np.linalg.norm(normal_error, axis=1), .95)),
                rmse_m=float(np.sqrt(np.mean((e**2).sum(axis=1)))),
                terminal_error_m=float(np.linalg.norm(e[-1])), terminal_speed_mps=float(np.linalg.norm(v[-1])),
                coverage=float(keep.mean()), duration_s=curve.duration_s, csv=provenance(path))


def verify_batch(root, label, summary, runs, pairs):
    design = read_json(root / "design.json")
    checks = read_json(root / summary)
    receipts = [root]
    if (root / "continuation").is_dir():
        receipts.append(root / "continuation")
    final = {}
    for folder in receipts:
        record = read_json(folder / "campaign.json")
        if provenance(folder / "design.json")["sha256"] != record["design_sha256"]:
            raise ValueError(f"Design changed in {folder}")
        for key, attempts in record["results"].items():
            for trial in attempts:
                run = trial.get("run")
                runs.append(dict(batch=label, experiment=key, status=trial["status"], run=run,
                                 safe_landing=trial.get("safe_landing"), closed=trial.get("runtime_closed")))
                final[key] = trial
    for route, comparison in checks["pairs"].items():
        groups = comparison["groups"]
        alternative = next(n for n in groups if n != "uniform")
        measured = {}
        fingerprint = set()
        for name in ("uniform", alternative):
            trial = final[f"{route}/{name}"]
            if not (trial["safe_landing"] and trial["runtime_closed"] and trial["audit"]["passed"]):
                raise ValueError(f"Unaudited pair {label}/{route}")
            fingerprint.add(trial["fingerprint"])
            ref = design["routes"][route]["references"][name]
            data = from_csv(Path(trial["run"]), ref)
            for metric, value in data.items():
                if metric not in ("csv", "duration_s"):
                    if abs(groups[name]["measured"][metric] - value) > 1e-7:
                        raise ValueError(f"Trace/CSV difference {label}/{route}/{name}/{metric}")
            measured[name] = data
        first, second = measured["uniform"], measured[alternative]
        if len(fingerprint) != 1 or abs(first["duration_s"] - second["duration_s"]) > 1e-8:
            raise ValueError(f"Unequal durations or conditions: {label}/{route}")
        reduction = 100. * (1. - second["p95_m"] / first["p95_m"])
        pairs.append(dict(batch=label, route=route, variant=alternative, reduction_pct=reduction,
                          condition=fingerprint.pop(), baseline=first, candidate=second))


def verify(folder, method="optimized"):
    runs, pairs = [], []
    validation = folder / "validation"
    result = "combined.json" if (validation / "combined.json").exists() else "summary.json"
    verify_batch(validation, "ranking", result, runs, pairs)
    optimized = folder / method
    for batch in [optimized, *sorted(optimized.glob("repeat*"))]:
        verify_batch(batch, batch.name, "summary.json", runs, pairs)
    by_route = defaultdict(list)
    for pair in pairs:
        if pair["batch"] != "ranking":
            by_route[pair["route"]].append(pair)
    routes = {}
    for route, group in sorted(by_route.items()):
        if len({p["condition"] for p in group}) > 1:
            raise ValueError(f"Cannot pool different conditions for {route}")
        summary = dict(pairs=len(group), wins=sum(p["reduction_pct"] > 0 for p in group),
                       reduction_pct=median(p["reduction_pct"] for p in group))
        for arm in ("baseline", "candidate"):
            summary[arm] = {metric: median(p[arm][metric] for p in group)
                            for metric in ("p95_m", "terminal_error_m", "terminal_speed_mps", "rmse_m")}
        routes[route] = summary
    stats = dict(attempts=dict(Counter(row["status"] for row in runs)),
                 method_attempts=dict(Counter(row["status"] for row in runs if row["batch"] != "ranking")),
                 route_median_pct=median(row["reduction_pct"] for row in routes.values()) if routes else None,
                 routes=routes)
    output = folder if method == "optimized" else optimized
    write_json(output / "verified.json", dict(**stats, pairs=pairs, attempts_full=runs,
                                                verifier=provenance(Path(__file__))))
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "route", "variant", "duration_s", "reduction_pct", "baseline_p95_m",
                         "candidate_p95_m", "baseline_terminal_m", "candidate_terminal_m",
                         "baseline_terminal_mps", "candidate_terminal_mps", "baseline_csv", "candidate_csv"])
        for pair in pairs:
            a, b = pair["baseline"], pair["candidate"]
            writer.writerow([pair["batch"], pair["route"], pair["variant"], a["duration_s"],
                             pair["reduction_pct"], a["p95_m"], b["p95_m"], a["terminal_error_m"],
                             b["terminal_error_m"], a["terminal_speed_mps"], b["terminal_speed_mps"],
                             a["csv"]["path"], b["csv"]["path"]])
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--method", choices=("optimized", "consensus", "transfer"), default="optimized")
    args = parser.parse_args()
    verify(args.folder.resolve(), args.method)
