"""Verify the frozen G4 response on current baseline paths without AirSim."""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path

from dual_target_control.route_curve import decode_route
from fast_panel import configuration
from run_g4_final import ROOT, BATCH, PILOT, PILOT_METHOD, read_json, store, provenance
from run_g4_b import load_model
from trajectory_research.baselines import build_plans
from trajectory_research.closed_loop_model import ClosedLoop
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_field_guard import clearances
from trajectory_research.settling import predict_settling


def main():
    source = ROOT / "reports/g4_b_20261217/response.json"
    dest = ROOT / "reports/g4_response_12x12x5"
    field = ROOT / "configs/small_field.json"
    catalog = ROOT / "configs/small_field_routes.json"
    saved, rules, routes = map(read_json, (source, field, catalog))
    old = saved["rules"]
    changed = sorted(k for k in old.keys() | rules.keys() if old.get(k) != rules.get(k))
    gains = saved["training"]["gains"]
    if set(changed) - {"start", "launch", "waypoints", "bounds_zup_m"} or gains != configuration()["geometric_tracking"]:
        raise ValueError("Non-geometric settings or tracking gains changed")
    bounds = rules["bounds_zup_m"]
    if bounds != [[0, 0, 0], [12, 12, 5]] or Counter(len(r["waypoints"]) for r in routes.values()) != {2:10, 3:10, 4:10}:
        raise ValueError("Unexpected map or route population")
    prior = ClosedLoop(saved["parameters"], gains, old)
    pilot = BATCH / PILOT[0] / "plans.json"
    model = read_json(pilot)[PILOT_METHOD]["toppquad"]["plan"]["toppquad"]["dynamics_model"]
    transfer = dict(source=provenance(source), changed=changed, refit=False, airsim_validation=False,
                    training_rules=old, current_sources=[provenance(ROOT / m["path"]) for m in saved["source_files"]])
    artifact = dict(saved, rules=rules, transfer=transfer)
    rows = []
    with TemporaryDirectory() as tmp:
        store(Path(tmp)/"response.json", artifact)
        current = load_model(Path(tmp))
        forecast = AttitudeForecast(current, model)
        for name, route in routes.items():
            cfg = configuration([*route["waypoints"], route["goal"]], rules["start"])
            for method, plan in build_plans(cfg["small_field"], name, route["seed"]).items():
                curve = decode_route(plan)
                prediction = predict_settling(current, curve, verify=True)
                if prediction != predict_settling(prior, curve, verify=True):
                    raise ValueError(f"Response mismatch: {name}/{method}")
                attitude, state, _ = forecast.predict(curve, return_states=True)
                p = state[:, :3] * [1., 1., -1.]
                margin = min(clearances(p.min(axis=0), p.max(axis=0), bounds))
                rows.append(dict(route=name, method=method, clearance_m=margin,
                                 confirm_s=prediction["confirm_s"], attitude_confirm_s=attitude["confirm_s"]))
    if len(rows) != 120:
        raise ValueError("Incomplete coverage")
    dest.mkdir(exist_ok=True)
    store(dest/"response.json", artifact)
    load_model(dest)
    summary = dict(equal_predictions=len(rows), min_predicted_center_clearance_m=min(r["clearance_m"] for r in rows),
                   outside=sum(r["clearance_m"] < 0 for r in rows))
    store(dest/"verification.json", dict(summary=summary, rows=rows, inputs=[provenance(p) for p in
          (field, catalog, pilot, dest/"response.json", Path(__file__).resolve())]))
    print(summary)


if __name__ == "__main__":
    main()
