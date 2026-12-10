"""Run all frozen small-field routes through the existing AirSim flight panel."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from report_small_field_retiming import ROOT, read


GEOMETRY_NAMES = {
    "hermite": "Hermite", "bezier": "Bézier", "bspline": "七次 B 样条",
    "minimum-snap": "四次 B 样条最小 snap",
    "ph-quintic": "三维 C² 五次 PH 样条", "alternating-peak": "交替峰值优化",
}


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def design(geometries=None):
    source = ROOT / "configs/small_field_routes.json"
    field = read(ROOT / "configs/small_field.json")
    presets = read(source)
    names = {key: GEOMETRY_NAMES[key] for key in (geometries or GEOMETRY_NAMES)}
    jobs = [f"pass/{geometry}/{arm}" for geometry in names for arm in ("ordinary", "toppquad")]
    for count in (3, 4, 5):
        for number in range(1, 11):
            name = f"random-{count}via-{number:02}"
            assert len(presets[name]["waypoints"]) == count and len(presets[name]["goal"]) == 3
    assert len(presets) == 30
    return dict(source_design=str(source), source_design_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                routes={key: dict(start=field["start"], waypoints=[*row["waypoints"], row["goal"]])
                        for key, row in presets.items()},
                route_names={key: row["label"] for key, row in presets.items()},
                geometry_names=names, jobs=jobs, small_field=field)


def unconfirmed_landing(flights, route_dir):
    recovered = set()
    for path in route_dir.glob("simulator_recovery*.json"):
        receipt = read(path)
        samples = receipt["readbacks"]
        if (receipt["verified"] is True and len(samples) >= 5
                and all(sample["landed"] is True and sample["api_control_enabled"] is False
                        and sample["contact"] == "DC_CollisionFloor"
                        and 0 <= sample["max_rotor_speed_rad_s"] < .001
                        and 0 <= sample["speed_mps"] < .03 for sample in samples)
                and all(a["timestamp_ns"] < b["timestamp_ns"] for a, b in zip(samples, samples[1:]))):
            recovered.add(receipt["run"])
    return any(not row["safe_landing"] and row["run"] not in recovered for row in flights)


def run(directory, geometries=None):
    frozen = design(geometries)
    jobs = frozen["jobs"]
    methods = ["_".join(job.split("/")[1:]) for job in jobs]
    if directory.exists():
        if read(directory / "design.json") != frozen:
            raise ValueError("当前路线或小场地配置与冻结设计不同")
        campaign = read(directory / "campaign.json")
    else:
        directory.mkdir(parents=True)
        write(directory / "design.json", frozen)
        campaign = dict(batches={})
        write(directory / "campaign.json", campaign)
    environment = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1")
    print(directory, flush=True)
    for route in frozen["routes"]:
        route_dir = directory / route
        route_dir.mkdir(exist_ok=True)
        audit_path = route_dir / "audit.json"
        entry = campaign["batches"].setdefault(route, dict(report=str(route_dir), attempts=[]))
        flights = read(audit_path)["flights"] if audit_path.is_file() else []
        if [row["method"] for row in flights] != methods[:len(flights)]:
            raise ValueError(f"批次记录与冻结顺序不一致 {route}")
        if unconfirmed_landing(flights, route_dir):
            raise RuntimeError(f"落地尚未确认 {route}")
        retries_without_records = 0
        while len(flights) < len(jobs):
            if design(geometries) != frozen:
                raise ValueError("批次运行期间路线或小场地配置发生变化")
            log_path = route_dir / f"attempt-{len(entry['attempts']) + 1:02}.log"
            print(f"{datetime.now():%H:%M:%S} {route} 启动 {len(flights)+1}–{len(jobs)}", flush=True)
            args = [sys.executable, str(ROOT / "python/fast_panel.py"), "--background", "--route-preset", route,
                    "--verify-flights", *jobs[len(flights):]]
            with log_path.open("x", encoding="utf-8") as stream:
                result = subprocess.run(args, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            reports = [Path(line.strip()) for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                       if "small_field_pilot_" in line]
            report = next((path for path in reversed(reports) if (path / "audit.json").is_file()), None)
            audited = read(report / "audit.json")["flights"] if report else []
            observed = [row["method"] for row in audited]
            if observed != methods[len(flights):len(flights)+len(observed)]:
                raise ValueError(f"回执记录与请求不一致 {route} {observed}")
            flights.extend(audited)
            passed = sum(row["passed"] for row in flights)
            entry["attempts"].append(dict(report=str(report) if report else None,
                                          log=str(log_path), process_exit=result.returncode,
                                          recorded=len(audited)))
            entry.update(passed=passed, recorded=len(flights), complete=len(flights)==len(jobs))
            write(audit_path, dict(requested=len(jobs), passed=passed, flights=flights))
            write(directory / "campaign.json", campaign)
            if unconfirmed_landing(audited, route_dir):
                raise RuntimeError(f"落地尚未确认 {route}")
            if not audited:
                retries_without_records += 1
                # Only retry a panel-reported connection/setup failure with no flight record.
                if not report or retries_without_records >= 2:
                    raise RuntimeError(f"批次缺少飞行回执 {route} {log_path}")
            print(f"{datetime.now():%H:%M:%S} {route} {len(flights)}/{len(jobs)} 已记录，{passed} 通过", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--geometry", choices=GEOMETRY_NAMES, action="append",
                        help="Run only the selected geometry and its two timing arms")
    args = parser.parse_args()
    raise SystemExit(run(args.directory.resolve(), args.geometry))
