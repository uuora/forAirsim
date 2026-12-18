"""Reproduce the positive-speed PH screen and compare it with a dense independent speed sweep."""
import argparse
from pathlib import Path

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g3_retiming import BATCH, PILOT_METHOD, provenance, read_json, write_json
from run_g4_joint import EPS, MODEL
from trajectory_research.g4_junctions import junctions


def sweep(j, speeds):
    # Minimize over the clock jerk by projecting onto the tangent of the thrust sphere.
    u, v, delta = j.tangent, j.second, j.jump
    scale = speeds[:, None] / np.linalg.norm(u)
    curve = v * scale**2
    center = -(curve @ u)/(u @ u)
    width = np.sqrt(np.maximum(0., j.amax**2-np.sum((curve+center[:, None]*u)**2, axis=1))/(u @ u))
    values = []
    for b in (center-width, center+width):
        f = curve + b[:, None]*u + [0., 0., j.gravity]
        size = np.linalg.norm(f, axis=1)
        n = f/size[:, None]
        pu = u-n*(n@u)[:, None]
        pd = (delta-n*(n@delta)[:, None])*scale**3
        d = np.sum(pu**2, axis=1)
        c = np.divide(-np.sum(pu*pd, axis=1), d, out=np.zeros_like(d), where=d>1e-20)
        values.append(np.linalg.norm(pd+pu*c[:, None], axis=1)/size)
    return np.minimum(*values)


def analyze():
    gravity = read_json(MODEL)["dynamics_model"]["nominal_gravity_mps2"]
    rows, inputs = [], []
    for file in sorted(BATCH.glob("random-*/plans.json")):
        base = read_json(file)[PILOT_METHOD]["baseline"]["plan"]
        inputs.append(provenance(file))
        for number, join in enumerate(junctions(decode_route(base), gravity), 1):
            speeds = np.linspace(0., join.limit(), 2001)[1:]
            values = sweep(join, speeds)
            sample = np.array([join.lower(s) for s in speeds[::50]])
            error = float(np.max(abs(sample-values[::50])))
            if error > 1e-8:
                raise ValueError("Projection mismatch")
            ranges = {}
            for budget in (0., .001, EPS):
                intervals = join.allowed(budget)
                present = np.zeros(len(speeds), dtype=bool)
                for a,b in intervals:
                    present |= (speeds >= a-1e-9) & (speeds <= b+1e-9)
                if np.any((present != (values <= budget)) & (abs(values-budget) > 1e-8)):
                    raise ValueError(f"Interval mismatch {file} {number} {budget}")
                ranges[str(budget)] = intervals
            rows.append(dict(route=file.parent.name, waypoint=number, phase_s=join.phase,
                             maximum_speed_mps=float(join.limit()), intervals_mps=ranges,
                             maximum_projection_error=error))
    return dict(paths=len(inputs), junctions=len(rows), speeds_per_junction=len(speeds),
                strict=sum(bool(r["intervals_mps"]["0.0"]) for r in rows),
                disconnected_example=sum(len(r["intervals_mps"]["0.001"]) > 1 for r in rows),
                engineering_budget=EPS, max_error=max(r["maximum_projection_error"] for r in rows),
                inputs=inputs, rows=rows, source=provenance(Path(__file__).resolve()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = analyze()
    write_json(args.destination, report)
    print({k:v for k,v in report.items() if k not in ("rows", "inputs")})
