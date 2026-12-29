"""Describe protocol 20 offline predictions only. No AirSim calls or selection."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median

NOMINAL_S = .021
LIMIT_MPS = 1.60


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def aggregate(values, func=median):
    values = [x for x in values if finite(x)]
    return func(values) if values else None


def flatten(row):
    pred = row.get("predicted") or {}
    checks = row.get("checks") or {}
    g4 = row.get("g4") or {}
    gradient = g4.get("gradient") or {}
    duration = row.get("duration_s", row.get("reference_duration_s"))
    confirm = pred.get("confirm_s")
    peak = row.get("forecast_peak_speed_mps")
    valid = (row["status"] == "ready" and checks.get("passed") is True
             and all(pred.get(k) is True for k in ("end_passed", "observed", "ordered"))
             and pred.get("reexit") is False and pred.get("limited_ticks") == 0
             and all(finite(x) and x >= 0 for x in (duration, confirm, peak, pred.get("end_index")))
             and duration > 0 and peak <= LIMIT_MPS)
    rec = dict(route=row["route"], method=row["method"], arm=row["arm"], status=row["status"],
               timed=valid, reference_duration_s=duration, confirm_s=confirm,
               task_s=max(duration, confirm) if valid else None,
               sampled_task_s=max(NOMINAL_S*pred["end_index"], confirm) if valid else None,
               p95_m=pred.get("p95_m"), rmse_m=pred.get("rmse_m"), forecast_peak_speed_mps=peak,
               peak_18ms_mps=(row.get("stress") or {}).get("18", {}).get("peak_mps"),
               peak_24ms_mps=(row.get("stress") or {}).get("24", {}).get("peak_mps"),
               forecast_clearance_m=row.get("forecast_clearance_m"),
               reference_peak_mps=checks.get("peak_speed_mps"),
               reference_peak_mps2=checks.get("peak_acceleration_mps2"),
               geometry_sha256=row.get("geometry_sha256"), trajectory_sha256=row.get("trajectory_sha256"),
               gradient_source=gradient.get("terminal_source"),
               terminal_reason=gradient.get("terminal_reason"),
               error_gradient_reason=gradient.get("error_gradient_reason"),
               error_projection_norm=gradient.get("error_projection_norm"),
               braking_exchange_price=gradient.get("braking_exchange_price"),
               braking_skip=gradient.get("braking_skip"),
               max_geometry_error_m=g4.get("max_geometry_error_m"),
               max_jump_rad_s=g4.get("max_jump_rad_s"), dynamics=g4.get("dynamics"),
               rotor_screen=g4.get("rotor_screen"), rotor_scale=g4.get("rotor_scale"),
               retiming_s=row.get("retiming_s"), error=row.get("error"))
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in rec.items()}


def compare(g4, other, control):
    reasons = []
    if not g4 or not g4["timed"]:
        reasons.append("G4 missing or invalid forecast")
    if not other or not other["timed"]:
        reasons.append("control missing or invalid forecast")
    if g4 and other and g4["geometry_sha256"] != other["geometry_sha256"]:
        reasons.append("geometry mismatch")
    meta = g4 or other
    pair = dict(route=meta["route"], method=meta["method"], control=control, valid=not reasons,
                exclusion=", ".join(reasons))
    for key in ("reference_duration_s", "confirm_s", "task_s", "sampled_task_s", "p95_m",
                "rmse_m", "forecast_peak_speed_mps"):
        a = g4.get(key) if g4 else None
        b = other.get(key) if other else None
        pair["g4_"+key] = a
        pair["control_"+key] = b
        delta = a - b if not reasons and finite(a) and finite(b) else None
        stem, unit = key.rsplit("_", 1)
        pair[f"{stem}_delta_{unit}"] = delta
        pair[stem+"_gain_pct"] = -100.*delta/b if delta is not None and b > 0 else None
    return pair


def summarize_pairs(pairs):
    valid = [r for r in pairs if r["valid"]]
    stats = dict(pairs_seen=len(pairs), ready_pairs=len(valid))
    for metric in ("reference_duration", "confirm", "task", "sampled_task", "p95", "rmse"):
        unit = "m" if metric in ("p95", "rmse") else "s"
        column = metric+"_delta_"+unit
        values = [r[column] for r in valid if finite(r[column])]
        stats[metric] = dict(n=len(values), better=sum(v < 0 for v in values),
                             equal=values.count(0.), worse=sum(v > 0 for v in values),
                             median_delta=aggregate(values),
                             median_gain_pct=aggregate(r[metric+"_gain_pct"] for r in valid))
    return stats


def arm_counts(rows):
    record = dict(completed=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                  timed=sum(r["timed"] for r in rows))
    for col in ("forecast_peak_speed_mps", "peak_18ms_mps", "peak_24ms_mps",
                "reference_peak_mps", "reference_peak_mps2", "max_geometry_error_m", "max_jump_rad_s"):
        values = [r[col] for r in rows if finite(r[col])]
        record[col] = dict(n=len(values), maximum=aggregate(values, max))
        if col in ("forecast_peak_speed_mps", "peak_18ms_mps", "peak_24ms_mps"):
            record[col]["over_limit"] = sum(v > LIMIT_MPS for v in values)
    return record


def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]) if data else ["route", "method"])
        writer.writeheader()
        writer.writerows(data)


def summarize(folder):
    data = json.loads((folder / "summary.json").read_bytes())
    records = {k: flatten(v) for k, v in sorted(data["records"].items())}
    rows = list(records.values())
    if len(rows) != data["completed"]:
        raise ValueError("Record count differs from ledger")
    arms = list(("baseline", "toppquad", "g4") if data["planned"] == 360 else ("toppquad", "g4"))
    cells = sorted({(r["route"], r["method"]) for r in rows})
    pairs = []
    for route, method in cells:
        group = {a: records.get(f"{route}/{method}/{a}") for a in arms}
        for arm in arms[:-1]:
            if group["g4"] or group[arm]:
                pairs.append(compare(group["g4"], group[arm], arm))
    results = {}
    for arm in arms[:-1]:
        group = [p for p in pairs if p["control"] == arm]
        results[arm] = dict(planned=data["planned"]//len(arms),
                            all=summarize_pairs(group),
                            by_geometry={method: summarize_pairs([p for p in group if p["method"] == method])
                                         for method in sorted(set(r["method"] for r in rows))})
    g4 = [r for r in rows if r["arm"] == "g4"]
    result = dict(protocol=data["protocol"], airsim=False, planned=data["planned"],
                  completed=len(rows), finished=bool(data.get("finished")),
                  pending=data["planned"]-len(rows),
                  arms={a: arm_counts([r for r in rows if r["arm"] == a]) for a in arms},
                  comparisons=results, diagnostics=dict(
                      terminal_sources=dict(Counter(r["gradient_source"] or "unavailable" for r in g4)),
                      brake_adjustments=sum(finite(r["braking_exchange_price"]) for r in g4),
                      error_gradients=sum(finite(r["error_projection_norm"]) for r in g4),
                      rotor_stretches=sum(finite(r["rotor_scale"]) and r["rotor_scale"] > 1. for r in g4)))
    write_csv(folder / "records.csv", rows)
    write_csv(folder / "pairs.csv", pairs)
    (folder / "summary_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report = summarize(parser.parse_args().folder)
    print(report["completed"], "/", report["planned"], report["diagnostics"])
    for name, result in report["arms"].items():
        print(name, result["statuses"], result["forecast_peak_speed_mps"])
    for name, result in report["comparisons"].items():
        print("G4 vs", name, result["all"])
