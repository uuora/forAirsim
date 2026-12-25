"""Generate safe random SmallField routes for the current map."""

import json
from pathlib import Path

import numpy as np

from dual_target_control.small_field import reference_checks
from trajectory_research.baselines import build_plans
from dual_target_control.route_curve import decode_route


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261225
COUNTS = (2, 3, 4)
PER_COUNT = 10
START = np.array([6.0, 6.0, 1.5])
LOW = np.array([2.5, 2.5, 1.2])
HIGH = np.array([9.5, 9.5, 3.8])
MIN_POINT_DISTANCE = 1.5
MIN_TURN_COSINE = -0.75
MIN_CURVE_CLEARANCE = 0.8


def valid_geometry(points):
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(distances < MIN_POINT_DISTANCE):
        return False
    for left, middle, right in zip(points[:-2], points[1:-1], points[2:]):
        incoming = left - middle
        outgoing = right - middle
        cosine = float(np.dot(incoming, outgoing) /
                       (np.linalg.norm(incoming) * np.linalg.norm(outgoing)))
        if cosine < MIN_TURN_COSINE:
            return False
    return True


def make_field(base, points):
    return dict(base, start=START.tolist(), waypoints=points[1:].tolist())


def main():
    config_path = ROOT / "configs/small_field.json"
    routes_path = ROOT / "configs/small_field_routes.json"
    base = json.loads(config_path.read_text(encoding="utf-8-sig"))
    rng = np.random.Generator(np.random.PCG64(SEED))
    routes = {}
    accepted = 0
    for count in COUNTS:
        made = 0
        attempts = 0
        while made < PER_COUNT:
            attempts += 1
            if attempts > 10000:
                raise RuntimeError(f"Could not generate {count}-via routes")
            points = np.vstack((START, rng.uniform(LOW, HIGH, size=(count + 1, 3))))
            if not valid_geometry(points):
                continue
            field = make_field(base, points)
            name = f"random-{count}via-{made + 1:02d}"
            try:
                plans = build_plans(field, name, SEED, require_feasible=True)
            except (ValueError, np.linalg.LinAlgError):
                continue
            checks = [reference_checks(decode_route(plan)) for plan in plans.values()]
            if not all(check["passed"] for check in checks):
                continue
            if any(min(min_pos, max_bound - max_pos) < MIN_CURVE_CLEARANCE
                   for check in checks
                   for min_pos, max_pos, max_bound in zip(
                       check["min_position_zup_m"], check["max_position_zup_m"], [12., 12., 5.])):
                continue
            routes[name] = dict(label=f"随机 {count} 个中间点 · {made + 1:02d}",
                                waypoints=points[1:-1].round(3).tolist(),
                                goal=points[-1].round(3).tolist(), seed=SEED)
            made += 1
            accepted += 1
        print(f"{count}-via: {made} routes", flush=True)
    routes_path.write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    catalog_path = ROOT / "configs/baseline_experiments.json"
    catalog_routes = {
        name: dict(label=route["label"], start=START.round(3).tolist(),
                   waypoints=[*route["waypoints"], route["goal"]], seed=SEED)
        for name, route in routes.items()
    }
    catalog = dict(seed=SEED, random_generator="NumPy PCG64",
                   sampling_bounds_zup_m=[LOW.tolist(), HIGH.tolist()],
                   coordinate_decimals=3, min_pairwise_distance_m=MIN_POINT_DISTANCE,
                   min_turn_cosine=MIN_TURN_COSINE,
                   min_curve_clearance_m=MIN_CURVE_CLEARANCE,
                   routes=catalog_routes)
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"generated {accepted} routes with seed {SEED}")


if __name__ == "__main__":
    main()
