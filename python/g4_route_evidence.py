"""Describe every requested G4 route, including exclusions, without reselecting any trial."""
from collections import defaultdict
from datetime import datetime
import re
from statistics import median


REASONS = ("base_over_20cm", "candidate_over_20cm", "ratio_over_105pct",
           "base_reexit", "candidate_reexit")
EFFECTS = ("p95_reduction_pct", "earlier_pct", "earlier_ms", "duration_delta_s",
           "command_delta_s", "extra_planning_budget_s", "time_p95_reduction_pct",
           "arc_p95_reduction_pct", "earlier_10cm_ms", "rmse_delta_m", "peak_delta_m")


def host_timestamp(text):
    # Windows records seven decimal digits. Python 3.10 accepts at most six here.
    return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+(?=Z|[+-])", r"\1", text).replace("Z","+00:00"))


def violations(left, right):
    """Count overlapping reasons only for pairs that passed and confirmed."""
    x, y = float(left["p95_m"]), float(right["p95_m"])
    return dict(base_over_20cm=x > .20, candidate_over_20cm=y > .20,
                ratio_over_105pct=y/x > 1.05, base_reexit=left["reexit"] == "True",
                candidate_reexit=right["reexit"] == "True")


def route_effects(summary, runs, pairs):
    protocol = summary["protocol"]
    rounds = protocol["rounds"]
    index = {(r["route"], r["round"], r["arm"]): r for r in runs}
    grouped = defaultdict(list)
    for p in pairs:
        grouped[p["route"], p["base"], p["arm"]].append(p)
    results = []
    for name in summary["contrasts"]:
        base, arm = name.split("_vs_")
        for route, task in summary["routes"].items():
            selected = grouped[route, base, arm]
            ready = task["status"] == "ready"
            if len(selected) != len({r["round"] for r in selected}) or len(selected) > rounds:
                raise ValueError("Repeated pair")
            flags, offset, waiting = [], [], []
            for p in selected:
                a, b = (index[route, p["round"], k] for k in (base, arm))
                if a["status"] != "passed" or b["status"] != "passed" or not ready:
                    raise ValueError("Comparison includes an ineligible flight")
                reasons = violations(a, b)
                if any(reasons.values()) != (p["same_quality"] == "False"):
                    raise ValueError("Inconsistent same-quality classification")
                flags.append(reasons)
                # Confirmation can precede reference end. Preserve signed offsets.
                delay = lambda r: float(r["confirm_s"]) - float(r["reference_s"])
                offset.append(1000.*(delay(a) - delay(b)))
                waiting.append(1000.*((float(a["confirm_s"])-float(a["set_s"])) -
                                     (float(b["confirm_s"])-float(b["set_s"]))))
                if abs(offset[-1]-1000.*float(p["duration_delta_s"])-float(p["earlier_ms"])) > .001:
                    raise ValueError("Confirmation decomposition does not close")
            n = len(flags)
            eligible = sum(not any(f.values()) for f in flags)
            refs = task["references"]
            result = dict(base=base, arm=arm, route=route, planned_pairs=rounds,
                          rejected_pairs=0 if ready else rounds, unmatched_pairs=rounds-n if ready else 0,
                          pairs=n, same_quality_pairs=eligible, complete=n == rounds, strict=eligible == rounds,
                          candidate_fallback=refs[arm]["fallback"] if ready else None,
                          same_reference=refs[base]["trajectory_sha256"] == refs[arm]["trajectory_sha256"]
                          if ready else None,
                          **{k: sum(f[k] for f in flags) for k in REASONS},
                          only_base_over_20cm=sum(f["base_over_20cm"] and sum(f.values()) == 1 for f in flags),
                          earlier_count=sum(float(p["earlier_ms"]) > 0 for p in selected),
                          lower_p95_count=sum(float(p["p95_reduction_pct"]) > 0 for p in selected),
                          offset_saved_ms=median(offset) if n else None,
                          dwell_saved_ms=median(waiting) if n else None)
            for key in EFFECTS:
                result[key] = median(float(p[key]) for p in selected) if n else None
            results.append(result)
    return results


def sensitivity(values):
    """Descriptive range of leave-one-route-out medians, not an uncertainty interval."""
    if not values:
        return None
    leave_one_out = [median(values[:i]+values[i+1:]) for i in range(len(values))] if len(values)>1 else []
    return dict(median=median(values), positive=sum(x>0. for x in values),
                min=min(values), max=max(values),
                omit_one_min=min(leave_one_out, default=None), omit_one_max=max(leave_one_out, default=None))


def breakdown(summary, rows):
    accounting = ("planned_pairs", "rejected_pairs", "unmatched_pairs", "pairs", "same_quality_pairs",
                  *REASONS, "only_base_over_20cm")
    result = {}
    for name, contrast in summary["contrasts"].items():
        subset = [r for r in rows if r["base"]+"_vs_"+r["arm"] == name]
        totals = {k: sum(r[k] for r in subset) for k in accounting}
        if totals["planned_pairs"] != totals["rejected_pairs"] + totals["unmatched_pairs"] + totals["pairs"]:
            raise ValueError("Lost a requested route or repetition")
        totals.update(same_reference_pairs=sum(r["pairs"] for r in subset if r["same_reference"]),
                      candidate_fallback_pairs=sum(r["pairs"] for r in subset if r["candidate_fallback"]))
        result[name] = dict(accounting=totals)
        for group, selected in (("all", [r for r in subset if r["pairs"]]),
                                ("complete", [r for r in subset if r["complete"]]),
                                ("same_quality", [r for r in subset if r["strict"]])):
            stats = contrast[group]
            if (len(selected) != stats["routes"] or sum(r["pairs"] for r in selected) != stats["pairs"]
                    or sum(r["same_quality_pairs"] for r in selected) != stats["same_quality_pairs"]):
                raise ValueError("Route and pair counts disagree with the audited comparison")
            result[name][group] = dict(routes=len(selected), pairs=stats["pairs"],
                                       same_reference_pairs=sum(r["pairs"] for r in selected if r["same_reference"]))
            for k in (*EFFECTS, "offset_saved_ms", "dwell_saved_ms"):
                value = sensitivity([r[k] for r in selected])
                result[name][group][k] = value
                if value and k in EFFECTS and abs(value["median"]-stats["medians"][k]) > 1e-6:
                    raise ValueError(f"Route-weighted median changed for {name} {k}")
    return result
