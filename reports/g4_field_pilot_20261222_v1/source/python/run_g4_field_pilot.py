"""Freeze and run a small development batch with the forecast field screen."""
import argparse
import importlib.util
from pathlib import Path
from time import perf_counter

from dual_target_control.g4_polling import wait_for_status
from dual_target_control.g4_sample_timing import SampleTiming
from run_g4_attitude import BATCH, B_FOLDER, FILES, OBSERVATION, ROOT, check_task, load_model
from run_g4_refined import completed_trial, preflight, provenance, read_json, write_json
from trajectory_research.g4_guarded_planning import FieldConstrainedPlanning
from trajectory_research.toppquad import NODE_COUNT, UPSTREAM, author_solver


SOURCES = [*FILES, Path(__file__).resolve(), Path(SampleTiming.additional_source_paths[-1]),
           ROOT / "python/trajectory_research/g4_guarded_planning.py",
           ROOT / "python/trajectory_research/g4_field_guard.py", BATCH / "run.py"]
ARMS = ("g2", "balanced")


def freeze(folder, parent, routes, reserve):
    prior = preflight(parent)
    _, upstream, adapted = author_solver()
    response = load_model(B_FOLDER)
    study = dict(parent=provenance(parent / "design.json"), sources=[provenance(f) for f in SOURCES],
                 response=provenance(B_FOLDER / "response.json"), reserve_m=reserve, observation=OBSERVATION,
                 g2=dict(commit=UPSTREAM, upstream_sha256=upstream, adapted_sha256=adapted, nodes=NODE_COUNT,
                         rotor_thrust_step_limit_n=None), routes={})
    folder.mkdir(parents=True)
    for source in SOURCES:
        snapshot = folder / "source" / source.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    for name in routes:
        previous = prior["routes"][name]
        if previous["status"] != "ready":
            raise ValueError(f"Parent route {name} was rejected")
        start = perf_counter()
        planner = FieldConstrainedPlanning(previous, response, reserve)
        refs = planner.plan()
        check_task(dict(previous, references=refs, order=list(refs)), previous)
        study["routes"][name] = dict(references={arm: refs[arm] for arm in ARMS},
                                    model=previous["dynamics_model"], search=planner.log,
                                    wall_s=planner.wall, planning_wall_s=perf_counter()-start)
        print(name, {arm: refs[arm]["preflight_status"] for arm in ARMS}, flush=True)
    design = folder / "design.json"
    write_json(design, study)
    (folder / "design.sha256").write_text(provenance(design)["sha256"], encoding="ascii")


def fly(folder):
    design = folder / "design.json"
    digest = provenance(design)["sha256"]
    study = read_json(design)
    if (digest != (folder / "design.sha256").read_text("ascii")
            or study["sources"] != [provenance(f) for f in SOURCES]
            or study["response"] != provenance(B_FOLDER / "response.json")):
        raise ValueError("Changed pilot design, sources or response")
    spec = importlib.util.spec_from_file_location("field_pilot_batch", BATCH / "run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.wait_for = wait_for_status
    batch.TimedRuntime = SampleTiming
    receipt = folder / "campaign.json"
    record = read_json(receipt) if receipt.exists() else dict(design_sha256=digest, results={})
    if record["design_sha256"] != digest:
        raise ValueError("Changed design since first attempt")
    results = record["results"]
    for row in results.values():
        if row["status"] != "field_rejected":
            completed_trial(row)
    for name, route in study["routes"].items():
        for arm, ref in route["references"].items():
            key = f"{name}/{arm}"
            if key in results:
                continue
            row = dict(status=ref["preflight_status"], field=ref["field"],
                       fallback=ref["fallback"], reference_duration_s=ref["duration_s"])
            results[key] = row
            if row["status"] == "field_rejected":
                batch.write(receipt, record)
                continue
            field = ref["plan"]["route"]["small_field"]
            config = batch.configuration(field["waypoints"], field["start"])
            gains = read_json(B_FOLDER / "response.json")["training"]["gains"]
            if config["small_field"] != field or config["geometric_tracking"] != gains:
                raise ValueError("Changed field settings or tracking gains")
            config["airsim"]["require_fresh"] = True
            config["settling_observation"] = study["observation"]
            row.update(status="running", started=batch.now())
            batch.write(receipt, record)
            try:
                batch.fly(config, route["model"], name, ref["plan"], row)
            finally:
                row["finished"] = batch.now()
                batch.write(receipt, record)
            completed_trial(row)
            print(key, row["status"], row.get("run"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--parent", type=Path)
    actions.add_argument("--airsim", action="store_true")
    parser.add_argument("--route", action="append")
    parser.add_argument("--reserve-m", type=float, default=0.)
    args = parser.parse_args()
    if args.airsim:
        fly(args.folder.resolve())
    else:
        if not args.route or len(set(args.route)) != len(args.route):
            parser.error("Specify each pilot route once using --route")
        freeze(args.folder.resolve(), args.parent.resolve(), args.route, args.reserve_m)
