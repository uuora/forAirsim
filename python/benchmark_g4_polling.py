"""Isolated status-read cost on constructed snapshots. Does not start a flight or RPC."""
import argparse
from pathlib import Path
from threading import Lock
from time import perf_counter_ns, process_time_ns

import numpy as np

from dual_target_control.g4_polling import BatchStatus
from dual_target_control.route_curve import decode_route
from run_g3_retiming import ROOT, provenance, read_json, write_json


def benchmark(folder, repetitions=40):
    if repetitions < 2:
        raise ValueError("At least two reads per case")
    design = read_json(folder/"design.json")
    source = provenance(folder/"design.json")
    if source["sha256"] != (folder/"design.sha256").read_text("ascii"):
        raise ValueError("Changed design")
    rows = []
    for name, task in design["routes"].items():
        if task["status"] != "ready":
            continue
        for arm in design["arms"]:
            plan = task["references"][arm]["plan"]
            curve = decode_route(plan)
            # Explicitly bypass the runtime constructor. This is a data-only copy benchmark.
            obj = BatchStatus.__new__(BatchStatus)
            obj._lock = Lock()
            obj._snap = dict(connected=True, status="RUNNING", running=True, result_ready=False, run_dir="",
                             message="running", config=dict(curve_experiment=dict(plan=plan)), targets=[],
                             planned_path=curve.sample(np.linspace(0., curve.duration_s, 180)).tolist(),
                             trail=curve.sample(np.linspace(0., curve.duration_s, 450)).tolist())
            compact = obj.batch_status()
            full = obj.snapshot()
            if compact != {key: full[key] for key in compact}:
                raise ValueError("Status readings differ")
            for i in range(repetitions):
                calls = [("full", obj.snapshot), ("status", obj.batch_status)]
                for label, call in calls[::-1] if i % 2 else calls:
                    cpu, wall = process_time_ns(), perf_counter_ns()
                    result = call()
                    cost = perf_counter_ns()-wall
                    rows.append(dict(route=name, arm=arm, kind=label, iteration=i,
                                     wall_ms=cost*1e-6, cpu_ms=(process_time_ns()-cpu)*1e-6))
                    if result["status"] != "RUNNING":
                        raise ValueError("Status changed")
                    del result
    summary = {}
    for label in ("full", "status"):
        samples = [r["wall_ms"] for r in rows if r["kind"] == label]
        if not samples:
            raise ValueError("No ready references")
        summary[label] = dict(n=len(samples), median_ms=float(np.median(samples)),
                              p95_ms=float(np.percentile(samples, 95)))
    report = dict(benchmark="synthetic status payload with frozen plan, 180 reference and 450 trail points",
                  limitation="No RPC, actual flight timing, other threads or causal inference",
                  design=source, sources=[provenance(path) for path in (Path(__file__).resolve(),
                          ROOT/"python/dual_target_control/runtime.py", ROOT/"python/dual_target_control/g4_polling.py")],
                  repetitions=repetitions, summary=summary, samples=rows)
    write_json(folder/"polling_cost.json", report)
    print(summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repetitions", type=int, default=40)
    args = parser.parse_args()
    benchmark(args.folder.resolve(), args.repetitions)
