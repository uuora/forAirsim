"""Audit frozen G4 trials and pair same-condition outcomes without dropping failed requests."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

from run_g3_retiming import ROOT, read_json, write_json, provenance
from run_g4_c import schedule
from verify_g4_c import measure


CONTRASTS = (("smooth", "a"), ("jerk", "a"), ("smooth", "b"), ("a", "ab"), ("b", "ab"),
             ("b", "bc"), ("ab", "abc"), ("bc", "abc"), ("g2", "abc"), ("g2", "a"), ("g2", "b"))


def pair(route, number, base, candidate, a, b, quality):
    if a["condition"] != b["condition"]:
        raise ValueError("Unmatched flight conditions")
    ratio = b["p95_m"]/a["p95_m"]
    valid = (max(a["p95_m"], b["p95_m"]) <= quality["absolute_p95_m"]
             and ratio <= quality["max_p95_ratio"] and a["reexit"] is False and b["reexit"] is False)
    return dict(route=route, round=number, base=base, arm=candidate,
                before_s=a["confirm_s"], after_s=b["confirm_s"],
                earlier_ms=1000.*(a["confirm_s"]-b["confirm_s"]),
                earlier_pct=100.*(1.-b["confirm_s"]/a["confirm_s"]),
                p95_before_m=a["p95_m"], p95_after_m=b["p95_m"], p95_reduction_pct=(1.-ratio)*100.,
                duration_delta_s=b["duration_s"]-a["duration_s"],
                command_delta_s=b["command_to_confirm_wall_s"]-a["command_to_confirm_wall_s"],
                same_quality=valid, fallback=b["fallback"], condition=a["condition"])


def group(rows):
    by_route = defaultdict(list)
    for row in rows:
        by_route[row["route"]].append(row)
    metrics = ("earlier_ms", "earlier_pct", "p95_reduction_pct", "duration_delta_s", "command_delta_s")
    routes = {name: {key: median(x[key] for x in values) for key in metrics}
              for name, values in by_route.items()}
    values = {key: median(x[key] for x in routes.values()) for key in metrics} if routes else {}
    return dict(pairs=len(rows), routes=len(routes), p95_wins=sum(x["p95_reduction_pct"]>0 for x in rows),
                earlier=sum(x["earlier_ms"]>0 for x in rows), fallbacks=sum(bool(x["fallback"]) for x in rows),
                medians=values, per_route=routes)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def verify(folder):
    design = read_json(folder/"design.json")
    campaign = read_json(folder/"campaign.json")
    digest = provenance(folder/"design.json")["sha256"]
    if (campaign["design_sha256"] != digest or (folder/"design.sha256").read_text("ascii") != digest
            or design["task"] != "g4_joint" or "finished" not in campaign):
        raise ValueError("Missing completion or changed design")
    for item in design["sources"]:
        snapshot = folder/"source"/item["path"]
        if provenance(snapshot)["sha256"] != item["sha256"]:
            raise ValueError("Missing or changed source snapshot")
    for item in design["inputs"]:
        if provenance(ROOT/item["path"]) != item:
            raise ValueError("Input changed since freezing")
    if set(campaign["results"]) != {key for key, *_ in schedule(design)}:
        raise ValueError("Flight ledger and schedule differ")
    attempts, outcomes = Counter(), Counter()
    rows, pairs, runs = [], [], {}
    seen = set()
    matched = defaultdict(dict)
    by_route = defaultdict(set)
    for route, task in design["routes"].items():
        if task["status"] != "ready":
            outcomes["planning_rejected"] += len(design["arms"])*design["rounds"]
    for key, route, task, arm in schedule(design):
        history = campaign["results"][key]
        attempts.update(r["status"] for r in history)
        for attempt in history:
            if not attempt["runtime_closed"] or (attempt["run"] and not attempt["safe_landing"]):
                raise ValueError("Missing simulator release evidence")
            if attempt["run"]:
                path = Path(attempt["run"]).resolve()
                if path in seen:
                    raise ValueError("Reused flight")
                seen.add(path)
        row = history[-1]
        number = int(key.split("/")[0])
        ref = task["references"][arm]
        status = row["status"]
        result = dict(route=route, round=number, arm=arm, status=status, attempts=len(history),
                      reference_s=ref["duration_s"], fallback=ref["fallback"], run=row["run"],
                      error=row.get("runtime_error") or row.get("audit", {}).get("error"),
                      p95_m=None, rmse_m=None, confirm_s=None, reexit=None, max_gap_s=None, peak_tilt_deg=None,
                      prediction_s=ref["predicted"]["confirm_s"], predicted_p95_m=ref["predicted"]["p95_m"])
        if status == "passed":
            data = measure(Path(row["run"]), ref, row)
            data.update(fallback=ref["fallback"])
            runs[key] = data
            by_route[route].add(data["condition"])
            result.update({k:data[k] for k in result if k in data})
            if not data["observed"] or data["confirm_s"] is None:
                status = "unconfirmed"
            else:
                matched[route, number][arm] = data
        result["status"] = status
        outcomes[status] += 1
        rows.append(result)
    if any(len(fps) > 1 for fps in by_route.values()):
        raise ValueError("Different conditions on the same route")
    contrasts = {}
    for base, arm in CONTRASTS:
        selected = [pair(route, number, base, arm, items[base], items[arm], design["quality"])
                    for (route, number),items in matched.items() if base in items and arm in items]
        pairs.extend(selected)
        counts = Counter(r["route"] for r in selected if r["same_quality"])
        complete = [r for r in selected if counts[r["route"]] == design["rounds"]]
        contrasts[f"{base}_vs_{arm}"] = dict(all=group(selected), same_quality=group(complete))
    requested = len(design["routes"])*len(design["arms"])*design["rounds"]
    if sum(outcomes.values()) != requested:
        raise ValueError("Incorrect request count")
    summary = dict(stage=design["stage"], requested=requested, outcomes=dict(outcomes), attempts=dict(attempts),
                   flights=len(seen), audited=len(runs), reexits=sum(r["reexit"] is True for r in runs.values()))
    report = dict(**summary, contrasts=contrasts, runs=runs, campaign=provenance(folder/"campaign.json"),
                  design_sha256=digest, verifier=provenance(Path(__file__).resolve()))
    write_csv(folder/"runs.csv", rows)
    write_csv(folder/"pairs.csv", pairs)
    write_json(folder/"verified.json", report)
    print(summary)
    for name in ("jerk_vs_a", "smooth_vs_b", "ab_vs_abc", "g2_vs_abc"):
        stats = contrasts[name]
        print(name, stats["all"]["pairs"], stats["same_quality"]["pairs"], stats["all"]["medians"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder.resolve())
