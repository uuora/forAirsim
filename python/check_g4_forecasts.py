"""Audit the post-pilot forecast comparison against the portable development tables."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from check_g4_tables import check_table, checked_number, key_of, read, read_rows, require, sha256


def validate_group(rows, values):
    require(len(rows) == values["runs"] and len({r["route"] for r in rows}) == values["routes"],
            "Wrong forecast scope")
    for name in ("translation", "attitude"):
        counts = Counter(row[name+"_decision"] for row in rows)
        require(counts == values[name]["threshold_counts"], "Wrong error counts")
        for metric in ("p95_error_mm", "p95_abs_error_mm", "confirm_error_ms", "confirm_abs_error_ms"):
            grouped = defaultdict(list)
            for row in rows:
                x = row[name+"_"+metric]
                if x:
                    grouped[row["route"]].append(float(x))
            result = median(median(v) for v in grouped.values()) if grouped else None
            if result is None:
                require(values[name][metric] is None, "Missing time scored as zero")
            else:
                checked_number(values[name][metric], result, metric)
        require(values[name]["unconfirmed"] == sum(not r[name+"_confirm_error_ms"] for r in rows),
                "Incorrect missing forecast count")


def check_forecasts(root):
    dev, pilot, folder = (root/name for name in ("development_v1","pilot_v1","predictor_v1"))
    check_table(dev)
    check_table(pilot)
    report, small = read(dev/"summary.json"), read(pilot/"summary.json")
    result = read(folder/"comparison.json")
    forecast = read(folder/"forecasts.json")
    rows = read_rows(folder/"errors.csv")
    require(report["receipts"]["verified.json"] == result["report"]
            and sha256(folder/"forecasts.json") == result["forecast"]["sha256"]
            and forecast["design"]["sha256"] == report["design_sha256"], "Forecast identity changed")
    require(set(forecast["pilot_routes"]) == set(small["routes"])
            and set(forecast["predictions"]) == set(report["routes"]), "Different route sets")
    expected = {key_of(r):r for r in read_rows(dev/"runs.csv") if r["status"]=="passed"}
    require(len(rows)==len(expected) and {key_of(r) for r in rows}==set(expected), "Missing predictions")
    for row in rows:
        run = expected[key_of(row)]
        route,arm = row["route"],row["arm"]
        require(row["pilot"] == str(route in small["routes"]), "Pilot route classification")
        checked_number(row["p95_m"], run["p95_m"], "Flight error")
        checked_number(row["confirm_s"], run["confirm_s"], "Flight confirmation")
        prior = report["routes"][route]["references"][arm]["predicted"]
        new = forecast["predictions"][route][arm]
        for name,pred in (("translation",prior), ("attitude",new)):
            err = (pred["p95_m"]-float(run["p95_m"]))*1000.
            checked_number(row[name+"_predicted_p95_m"], pred["p95_m"], "P95 forecast")
            checked_number(row[name+"_p95_error_mm"], err, "P95 error")
            checked_number(row[name+"_p95_abs_error_mm"], abs(err), "Absolute P95 error")
            if pred["confirm_s"] is None:
                require(not row[name+"_confirm_error_ms"] and not row[name+"_confirm_abs_error_ms"],
                        "Scored a missing time")
            else:
                duration = (pred["confirm_s"]-float(run["confirm_s"]))*1000.
                checked_number(row[name+"_confirm_error_ms"], duration, "Signed confirmation error")
                checked_number(row[name+"_confirm_abs_error_ms"], abs(duration), "Absolute confirmation error")
            predicted, measured = pred["p95_m"]<=.2, float(run["p95_m"])<=.2
            status = ("correct_" if predicted==measured else "false_")+("pass" if predicted else "rejection")
            require(row[name+"_decision"]==status, "Changed 20 cm prediction")
    validate_group(rows, result["all"])
    validate_group([r for r in rows if r["pilot"]=="True"], result["pilot"])
    validate_group([r for r in rows if r["pilot"]=="False"], result["other"])
    return dict(confirmed=len(rows), excluded_pilot=result["pilot"]["runs"], other=result["other"]["runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(check_forecasts(parser.parse_args().root))
