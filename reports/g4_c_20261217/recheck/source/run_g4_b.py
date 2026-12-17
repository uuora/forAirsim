"""SmallField G4-B. Fit a response, test equal-time ranking, and plan before flight."""
import argparse
import hashlib
import importlib.util
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from run_g3_retiming import (BATCH, PILOT_METHOD, PILOT_ROUTES, ROOT, provenance,
                             read_json, write_json)
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from trajectory_research.closed_loop_model import ClosedLoop, metrics
from trajectory_research.g3_retiming import PathClock, uniform_and_threshold
from trajectory_research.model_identification import acceleration_series, fit_response


HOLDOUT = ("-02", "-07", "-10")
PILOT_DATA = ROOT / "outputs/small_field_g3_pilot_20261216"
VALIDATION_ROUTES = tuple(f"random-{n}via{suffix}" for n in (4, 5) for suffix in HOLDOUT)


def observations(run, duration):
    path = run / "trace.json"
    trace = read_json(path)
    t, _, _ = acceleration_series(trace, .1)
    if t[-1] < duration - 1e-8 or t[-2] >= duration:
        raise ValueError(f"Missing original terminal gate: {run}")
    states = trace["states"]
    error = np.array([np.subtract(s["position_zup_m"], s["reference_position_zup_m"]) for s in states])
    velocity = np.array([s["velocity_zup_mps"] for s in states])
    reference = np.array([s["reference_velocity_zup_mps"] for s in states])
    return dict(**metrics(error, velocity, reference), trace=provenance(path))


def training_data():
    campaign = BATCH / "campaign.json"
    examples, sources = [], []
    excluded = Counter()
    gains = None
    for key, row in read_json(campaign)["results"].items():
        if row["route"].endswith(HOLDOUT):
            excluded["held_out"] += 1
            continue
        if not (row["status"] == "passed" and row["audit"]["passed"] and row["safe_landing"]):
            excluded["not_passed"] += 1
            continue
        run = Path(row["run"])
        cfg = read_json(run / "config.json")
        if gains is not None and gains != cfg["geometric_tracking"]:
            raise ValueError("Mixed controller settings in training")
        gains = cfg["geometric_tracking"]
        source = run / "trace.json"
        arrays = acceleration_series(read_json(source), cfg["small_field"]["max_sample_gap_s"])
        examples.append(arrays)
        sources.append(dict(key=key, samples=len(arrays[0]), **provenance(source)))
    return examples, dict(campaign=provenance(campaign), excluded=dict(excluded), flights=len(examples),
                          samples=sum(len(e[0]) for e in examples), sources=sources, gains=gains)


def compare(first, second):
    result = {}
    for metric in ("p95_m", "terminal_error_m", "terminal_speed_mps", "rmse_m"):
        predicted = second["predicted"][metric] - first["predicted"][metric]
        measured = second["measured"][metric] - first["measured"][metric]
        result[metric] = dict(predicted_change=predicted, measured_change=measured,
                              matched=bool(measured * predicted > 0))
    return result


def assess_pilot(model):
    trials = {}
    for route in PILOT_ROUTES:
        folder = PILOT_DATA / route / "data"
        groups = read_json(folder / "references.json")["groups"]
        records = read_json(folder / "campaign.json")["results"]
        pair = {}
        for name in ("uniform", "local"):
            row = records[name][-1]
            if not row["audit"]["passed"] or not row["safe_landing"]:
                raise ValueError(f"Invalid pilot: {route}/{name}")
            curve = decode_route(groups[name]["plan"])
            run = Path(row["run"])
            if read_json(run / "config.json")["geometric_tracking"] != model.gains:
                raise ValueError("Pilot controller mismatch")
            pair[name] = dict(predicted=model.forecast(curve), measured=observations(run, curve.duration_s),
                              duration_s=curve.duration_s, condition=row["fingerprint"])
        if (abs(pair["uniform"]["duration_s"] - pair["local"]["duration_s"]) > 1e-8
                or pair["uniform"]["condition"] != pair["local"]["condition"]):
            raise ValueError(f"Non-comparable pilot: {route}")
        pair["delta"] = compare(pair["uniform"], pair["local"])
        trials[route] = pair
        print(route, pair["delta"]["p95_m"], flush=True)
    return trials


def identify(folder):
    started = perf_counter()
    examples, training = training_data()
    print("Training", training["flights"], "flights,", training["samples"], "frames", flush=True)
    parameters = fit_response(examples)
    print(parameters, flush=True)
    rules = read_json(ROOT / "configs/small_field.json")
    response = dict(parameters=parameters, training=training, rules=rules, held_out_suffixes=HOLDOUT,
                    fitting_wall_s=perf_counter() - started,
                    source_files=[provenance(Path(__file__)), *[provenance(ROOT / "python/trajectory_research" / file)
                                  for file in ("model_identification.py", "closed_loop_model.py")]])
    write_json(folder / "response.json", response)
    pilot = assess_pilot(ClosedLoop(parameters, training["gains"], rules))
    write_json(folder / "retrospective.json", pilot)


def load_model(folder):
    saved = read_json(folder / "response.json")
    if saved["rules"] != read_json(ROOT / "configs/small_field.json"):
        raise ValueError("Field settings changed")
    return ClosedLoop(saved["parameters"], saved["training"]["gains"], saved["rules"])


def validation_pair(base, original, slow_turns):
    """Fixed rule, independent of prediction. Shift time in both directions."""
    path, uniform, threshold, _ = uniform_and_threshold(base, original)
    variant = threshold
    if not slow_turns:
        if np.any(threshold.h <= 0):
            raise ValueError("Cannot invert a stationary clock")
        inverse = PathClock(uniform.anchors, uniform.h**2 / threshold.h)
        variant = inverse.scaled(uniform.times[-1])
        check = reference_checks(decode_route(variant.export(base, path, "inverse")))
        rules = path.spec["small_field"]
        scale = max(1., check["peak_speed_mps"] / rules["reference_speed_mps"],
                    np.sqrt(check["peak_acceleration_mps2"] / rules["reference_acceleration_mps2"]))
        duration = uniform.times[-1] * scale * 1.000001
        uniform, variant = uniform.scaled(duration), variant.scaled(duration)
    return {key: clock.export(base, path, key) for key, clock in
            (("uniform", uniform), ("slower_turns" if slow_turns else "faster_turns", variant))}


def validation_design(folder):
    model = load_model(folder)
    design = dict(task="ranking", response=provenance(folder / "response.json"),
                  gate=dict(required_pairs=6, required_matches=5, require_both_directions=True),
                  routes={}, rotor_thrust_recomputed=False)
    for index, route in enumerate(VALIDATION_ROUTES):
        path = BATCH / route / "plans.json"
        raw = read_json(path)[PILOT_METHOD]
        base, original = raw["baseline"]["plan"], raw["toppquad"]["plan"]
        start = perf_counter()
        plans = validation_pair(base, original, index % 2 == 0)
        design["routes"][route] = prepare_pair(model, plans, original, path, start, index)
    return design


def optimizer_design(folder, consensus=False, routes=PILOT_ROUTES):
    from trajectory_research.time_sensitivity import redistribute
    evidence = folder / "validation" / "combined.json"
    if not evidence.exists():
        evidence = folder / "validation" / "summary.json"
    ranking = read_json(evidence)
    validation = read_json(folder / "validation" / "design.json")
    model = load_model(folder)
    if not ranking["ranking_passed"] or validation["response"] != provenance(folder / "response.json"):
        raise ValueError("Model needs successful independent equal-duration ranking first")
    design = dict(task="redistribution", response=validation["response"], ranking=provenance(evidence),
                  routes={}, rotor_thrust_recomputed=False, baseline="smoothed_uniform",
                  primary_metric="p95_m", speed_filter_mps=.20)
    coefficients = None
    if consensus:
        source = ROOT / "reports/small_field_g3_terminal_refined_20261216/validation.json"
        archive = read_json(source)
        fitted = read_json(folder / "response.json")["training"]["sources"]
        if {Path(s["path"]).parent for s in archive["training_sources"]} != {Path(s["path"]).parent for s in fitted}:
            raise ValueError("FIR training split differs from the response model")
        coefficients = np.asarray(archive["coefficients"])
        design.update(fir_source=provenance(source), selection="minimize worst relative P95 of two models")
    for index, route in enumerate(routes):
        path = BATCH / route / "plans.json"
        raw = read_json(path)[PILOT_METHOD]
        base, original = raw["baseline"]["plan"], raw["toppquad"]["plan"]
        start = perf_counter()
        plans, details = redistribute(base, original, model, coefficients)
        pair = prepare_pair(model, plans, original, path, start, index)
        pair["search"] = details
        if details["fallback"]:
            pair["order"] = ["uniform"]
        design["routes"][route] = pair
    return design


def prepare_pair(model, plans, original, path, start, index):
    references = {}
    for name, plan in plans.items():
        curve = decode_route(plan)
        checks = reference_checks(curve)
        if not checks["passed"]:
            raise ValueError(f"Rejected {path}/{name}: {checks}")
        references[name] = dict(plan=plan, predicted=model.forecast(curve),
                                duration_s=curve.duration_s, checks=checks)
    durations = [ref["duration_s"] for ref in references.values()]
    if max(durations) - min(durations) > 1e-8:
        raise ValueError("Durations differ after export")
    order = list(references)
    if index % 4 in (1, 2):
        order.reverse()
    print(path.parent.name, [(k, round(v["predicted"]["p95_m"], 5)) for k, v in references.items()],
          flush=True)
    return dict(source=provenance(path), order=order, references=references,
                dynamics_model=original["toppquad"]["dynamics_model"], planning_wall_s=perf_counter()-start)


def freeze(folder, design):
    folder.mkdir(parents=True, exist_ok=False)
    design["sources"] = [provenance(p) for p in (
        Path(__file__), BATCH / "run.py", ROOT / "python/trajectory_research/closed_loop_model.py",
        ROOT / "python/trajectory_research/time_sensitivity.py", ROOT / "python/trajectory_research/curves.py",
        ROOT / "python/trajectory_research/g3_retiming.py", ROOT / "python/trajectory_research/toppquad.py",
        ROOT / "python/dual_target_control/geometric_control.py", ROOT / "configs/small_field.json",
        ROOT / "python/trajectory_research/model_identification.py", ROOT / "python/run_g3_retiming.py")]
    write_json(folder / "design.json", design)


def repeat_design(folder, number):
    if number == 1:
        return folder
    destination = folder / f"repeat{number}"
    source = folder / "design.json"
    if not destination.exists():
        design = read_json(source)
        groups = list(design["routes"].items())
        offset = (number - 1) % len(groups)
        routes = dict(groups[offset:] + groups[:offset])
        if number % 2 == 0:
            for task in routes.values():
                task["order"].reverse()
        destination.mkdir()
        write_json(destination / "design.json", dict(design, routes=routes, source_design=provenance(source),
                                                      repeat=number))
    elif read_json(destination / "design.json")["source_design"] != provenance(source):
        raise ValueError("Repeated design has changed")
    return destination


def analyze(design, results):
    pairs = {}
    for route, spec in design["routes"].items():
        groups = spec["references"]
        accepted = {}
        for name, ref in groups.items():
            attempts = results.get(f"{route}/{name}", [])
            if not attempts:
                continue
            row = attempts[-1]
            if (row.get("safe_landing") and row.get("runtime_closed") and row.get("status") == "passed"
                    and row.get("audit", {}).get("passed") and row.get("fingerprint")):
                accepted[name] = dict(predicted=ref["predicted"], condition=row["fingerprint"],
                                      measured=observations(Path(row["run"]), ref["duration_s"]))
        if len(accepted) != len(groups) or len({r["condition"] for r in accepted.values()}) != 1:
            continue
        alternative = next(n for n in groups if n != "uniform")
        pairs[route] = dict(groups=accepted, delta=compare(accepted["uniform"], accepted[alternative]))
    counts = Counter(row.get("status", "started") for attempts in results.values() for row in attempts)
    deltas = [pair["delta"]["p95_m"] for pair in pairs.values()]
    matched = [row for row in deltas if row["matched"]]
    summary = dict(status_counts=dict(counts), comparable=len(deltas), matches=len(matched), pairs=pairs)
    if design["task"] == "ranking":
        gate = design["gate"]
        signs = {np.sign(row["measured_change"]) for row in matched}
        summary["ranking_passed"] = (len(deltas) == gate["required_pairs"]
                                     and len(matched) >= gate["required_matches"]
                                     and (not gate["require_both_directions"] or signs == {1., -1.}))
    else:
        summary["fallback_routes"] = [key for key, row in design["routes"].items() if row["search"]["fallback"]]
        ratios = [1. - p["groups"]["g4_b"]["measured"]["p95_m"] /
                  p["groups"]["uniform"]["measured"]["p95_m"] for p in pairs.values()]
        summary["median_p95_reduction"] = float(np.median(ratios)) if ratios else None
    return summary


def fly(folder):
    # Use exactly the same simulator lifecycle, cleanup receipts and independent
    # audit as the original 30-route campaign. The flight code is never imported by identify.
    design_path = folder / "design.json"
    design = read_json(design_path)
    inputs = [design[key] for key in ("response", "fir_source", "ranking", "source_design") if key in design]
    for source in [*design["sources"], *inputs]:
        if provenance(ROOT / source["path"]) != source:
            raise ValueError(f"Frozen input changed: {source['path']}")
    spec = importlib.util.spec_from_file_location("small_field_batch", BATCH / "run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    receipt = folder / "campaign.json"
    design_hash = hashlib.sha256(design_path.read_bytes()).hexdigest()
    if receipt.exists():
        record = read_json(receipt)
        if record["design_sha256"] != design_hash:
            raise ValueError("Design changed since launch")
    else:
        record = dict(started=batch.now(), design_sha256=design_hash, results={})
    results = record["results"]
    for attempts in results.values():
        last = attempts[-1]
        if not last.get("runtime_closed") or (last.get("run") and not last.get("safe_landing")):
            raise RuntimeError("Unresolved previous flight")
    gains = read_json(ROOT / design["response"]["path"])["training"]["gains"]
    for route, task in design["routes"].items():
        for name in task["order"]:
            key = f"{route}/{name}"
            ref = task["references"][name]
            field = ref["plan"]["route"]["small_field"]
            cfg = batch.configuration(field["waypoints"], field["start"])
            if cfg["small_field"] != field or cfg["geometric_tracking"] != gains:
                raise ValueError("Flight and planning configuration differ")
            cfg["airsim"]["require_fresh"] = True
            attempts = results.setdefault(key, [])
            if attempts and attempts[-1].get("run"):
                continue
            while len(attempts) < 2:
                row = dict(started=batch.now(), status="running", reference_duration_s=ref["duration_s"])
                attempts.append(row)
                batch.write(receipt, record)
                print("Starting", key, row["started"], flush=True)
                try:
                    batch.fly(cfg, task["dynamics_model"], route, ref["plan"], row)
                finally:
                    row["finished"] = batch.now()
                    batch.write(receipt, record)
                print(key, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
                if not row.get("runtime_closed") or (row.get("run") and not row.get("safe_landing")):
                    raise RuntimeError("Simulator release not verified")
                if row.get("run"):
                    break
            if not attempts[-1].get("run"):
                raise RuntimeError("Simulator did not start")
        batch.write(folder / "summary.json", analyze(design, results))
    record["finished"] = batch.now()
    batch.write(receipt, record)
    summary = analyze(design, results)
    batch.write(folder / "summary.json", summary)
    print({k: v for k, v in summary.items() if k != "pairs"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["identify", "validation", "optimize", "consensus", "transfer", "fly"])
    parser.add_argument("--rounds", type=int, default=1, help="Counterbalance flight order across rounds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--airsim", action="store_true", help="Explicitly enable the frozen flight campaign")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.action == "identify":
        args.output.mkdir(parents=True, exist_ok=False)
        identify(args.output)
    elif args.action == "validation":
        freeze(args.output / "validation", validation_design(args.output))
    elif args.action == "optimize":
        freeze(args.output / "optimized", optimizer_design(args.output))
    elif args.action == "consensus":
        freeze(args.output / "consensus", optimizer_design(args.output, consensus=True))
    elif args.action == "transfer":
        freeze(args.output / "transfer", optimizer_design(args.output, consensus=True, routes=VALIDATION_ROUTES))
    elif args.airsim:
        if args.rounds < 1:
            parser.error("Rounds must be positive")
        for number in range(1, args.rounds + 1):
            fly(repeat_design(args.output, number))
    else:
        parser.error("Flight requires --airsim")


if __name__ == "__main__":
    main()
