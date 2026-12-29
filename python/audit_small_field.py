"""Recompute small-field acceptance from the frozen plan and AirSim samples."""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from dual_target_control.dynamics import generic_quadx_model

from dual_target_control.simulator import SMALL_FIELD_PAWN_KEY
from dual_target_control.small_field import (BODY_PROTOCOL_REVISION, COLLISION_PROTOCOL_REVISION,
                                              POINT_PROTOCOL_REVISION, centered_vehicle_bounds, expected_dynamics,
                                              flight_metrics, reference_checks, scaled_vehicle_bounds,
                                              start_tangent_yaw, total_tilt_deg)
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import (SPEED_PROTOCOL_REVISION, SPEED_LIMIT_MPS,
                                              phase_speed_peaks, valid_speed_policy)


def read(path):
    return json.loads(path.read_bytes())


def speed_audit(directory, states, fault=None):
    """Include phases outside trace.json and any rejected first over-limit frame."""
    samples = {"tracking": [s.get("velocity_zup_mps") for s in states]}
    if fault is not None:
        samples["tracking"].append(fault.get("velocity_zup_mps"))
    motion_file = directory / "phase_motion.json"
    motion = read(motion_file) if motion_file.is_file() else None
    aligned = True
    for stage in ("takeoff", "preparation", "landing"):
        path = directory / (stage + ".json")
        rows = read(path) if path.is_file() else []
        if stage == "preparation" and isinstance(rows, dict):
            rows = rows.get("samples", [])
        samples[stage] = [s.get("velocity") for s in rows]
        if motion is not None:
            # A last read before the hand-off, or a rejected frame, may have
            # no command row. Include it in the peak instead of discarding it.
            raw = [s.get("velocity_zup_mps") for s in motion.get(stage, [])]
            aligned &= bool(samples[stage] and raw[:len(rows)] == samples[stage])
            samples[stage].extend(raw)
    path = directory / "speed_fault.json"
    if path.is_file():
        samples["rejected"] = [read(path).get("velocity_zup_mps")]
    peaks = phase_speed_peaks(samples)
    return dict(limit_mps=SPEED_LIMIT_MPS, peaks_mps=peaks,
                  passed=aligned and "rejected" not in peaks and all(
                    v is not None and v <= SPEED_LIMIT_MPS for v in peaks.values()))


def audit_trial(directory):
    summary = read(directory / "summary.json")
    manifest = read(directory / "live_manifest.json")
    trace = read(directory / "trace.json")
    states, commands = trace["states"], trace["commands"]
    cleanup_file = directory / "cleanup.json"
    cleanup = read(cleanup_file) if cleanup_file.is_file() else {}
    safe = all(cleanup.get(key) is True for key in ("landed", "disarmed", "api_control_released"))
    rules = summary["config"]["small_field"]
    received = dict(run=str(directory), method=summary["method"], outcome=summary["outcome"], error=summary["error"],
                    policy=summary["route"]["policy"], safe_landing=safe, passed=False)
    strict_speed = ("measured_speed_limit_mps" in rules
                    or manifest["protocol_revision"] == SPEED_PROTOCOL_REVISION
                    or summary.get("protocol_revision") == SPEED_PROTOCOL_REVISION)
    if strict_speed:
        path = directory / "tracking_fault.json"
        received["speed_audit"] = speed_audit(directory, states, read(path) if path.is_file() else None)
    if not states:
        return received

    curve = decode_route(manifest["plan"])
    reference = reference_checks(curve)
    fault_path = directory / "tracking_fault.json"
    fault = read(fault_path) if fault_path.is_file() else None
    metrics = flight_metrics(states, curve, fault)
    clock = np.asarray([state["sim_timestamp_ns"] for state in states], dtype=np.int64)
    time = (clock - clock[0]) * 1e-9
    reference_positions = curve.sample(np.minimum(time, curve.duration_s))
    initial = read(directory / "curve_initial_state.json")
    yaw = np.r_[initial["actual_yaw_rad"], np.deg2rad([command["yaw_command_deg"] for command in commands])]
    yaw_changes = np.abs(np.rad2deg((np.diff(yaw) + np.pi) % (2*np.pi) - np.pi))
    yaw_limits = rules["max_yaw_rate_deg_s"] * np.maximum(np.diff(time, prepend=0.), .001)
    preparation = read(directory / "preparation.json")
    stages = [event["stage"] for event in preparation["events"]]
    settling = [row for row in preparation["samples"] if row["stage"] == "SETTLING" and row["new_state"]]
    n = rules["preparation"]["samples"]
    terminal_preparation = settling[-n:]
    limits = [rules["preparation"][key] for key in ("position_m", "speed_mps", "yaw_rad")]
    alignment = manifest["conditions"].get("preparation", {}).get("align_start_heading", False)
    target_yaw = start_tangent_yaw(curve) if alignment else 0.
    preparation_yaw_errors = np.abs(
        (np.asarray([row["yaw_rad"] for row in terminal_preparation]) - target_yaw + np.pi) % (2*np.pi) - np.pi)
    first = states[0]
    actual_start = np.asarray(first["position_zup_m"])
    position_ned = (actual_start * [1, 1, -1]).tolist()
    starting_errors = [np.linalg.norm(actual_start - rules["start"]),
                       np.linalg.norm(first["velocity_zup_mps"]),
                       abs((first["yaw_rad"] - target_yaw + np.pi) % (2*np.pi) - np.pi)]
    stamps = [row["sim_timestamp_ns"] for row in terminal_preparation if "sim_timestamp_ns" in row]
    spacing = np.diff(stamps) * 1e-9
    stage_order = ["MOVING_TO_START_ARRIVED", "PLANNING_STARTED", "REFERENCE_READY", "SETTLING_ARRIVED", "REFERENCE_STARTED"]
    if manifest["plan"].get("baseline"):
        stage_order = ["REFERENCE_READY", "SETTLING_ARRIVED", "REFERENCE_STARTED"]
    if alignment:
        stage_order.insert(stage_order.index("SETTLING_ARRIVED"), "SETTLING_STARTED")
    recorded = summary["metrics"] or {}
    snapshots = directory / "curve_source"
    settings = manifest["conditions"].get("loaded_settings", {})
    dynamics = summary["dynamics"]
    body_geometry = "vehicle_bounds_frd_m" in rules
    live_geometry = "vehicle_dimensions_m" in rules
    expected_protocol = (SPEED_PROTOCOL_REVISION if strict_speed
                         else COLLISION_PROTOCOL_REVISION if live_geometry
                         else BODY_PROTOCOL_REVISION if body_geometry else POINT_PROTOCOL_REVISION)
    checks = dict(
        reference_limits=reference["passed"],
        shared_clock=bool(np.allclose(time, [state["reference_elapsed_s"] for state in states], rtol=0., atol=1e-8)
                          and np.allclose(reference_positions, [state["reference_position_zup_m"] for state in states], rtol=0., atol=1e-8)),
        preparation=bool(all(stage in stages for stage in stage_order)
                         and [stages.index(stage) for stage in stage_order] == sorted(stages.index(stage) for stage in stage_order)
                         and len(stamps) == n and 0 <= (clock[0]-stamps[-1])*1e-9 <= rules["max_sample_gap_s"]
                         and np.all((spacing > 0.) & (spacing <= rules["max_sample_gap_s"]))
                         and np.all(np.asarray([row["errors"] for row in terminal_preparation]) <= limits)
                         and np.all(preparation_yaw_errors <= limits[2])
                         and np.all(np.asarray(starting_errors) <= limits)),
        recorded_tilt=bool(np.allclose([state["tilt_deg"] for state in states],
                                       [total_tilt_deg(state["orientation_ned_xyzw"]) for state in states], atol=1e-8, rtol=0.)),
        yaw_slew=bool(len(commands) == len(states) and np.all(yaw_changes <= yaw_limits + 1e-7)),
        telemetry_acceptance=metrics["control_error_gates_passed"],
        metrics_match=all(recorded.get(key) == value for key, value in metrics.items()),
        source_snapshots=bool(manifest["source_sha256"]) and all(
            (snapshots / Path(path).name).is_file() and
            hashlib.sha256((snapshots / Path(path).name).read_bytes()).hexdigest() == digest
            for path, digest in manifest["source_sha256"].items()),
        configuration=curve.spec["small_field"] == rules and manifest["protocol_revision"] == expected_protocol,
        physics=expected_dynamics(dynamics)
                and settings.get("Vehicles", {}).get(summary["config"]["airsim"]["vehicle"], {}).get("VehicleType") == "SimpleFlight",
        recording_disabled=settings.get("Recording", {}).get("Enabled") is False
                           and summary["config"]["airsim"]["aim_camera"] is False,
    )
    if alignment:
        start = next((event for event in preparation["events"] if event["stage"] == "SETTLING_STARTED"), {})
        # Initially, yaw commands must move toward the same heading used for
        # preparation, within the existing per-sample yaw slew.
        reference_velocity = curve.sample(np.minimum(time, curve.duration_s), derivative=1)
        launch = np.logical_and.accumulate(np.linalg.norm(reference_velocity[:, :2], axis=1) <= .2)
        yaw_errors = (target_yaw - yaw + np.pi) % (2*np.pi) - np.pi
        expected_step = np.clip(yaw_errors[:-1], -np.deg2rad(yaw_limits), np.deg2rad(yaw_limits))
        actual_step = (np.diff(yaw) + np.pi) % (2*np.pi) - np.pi
        checks["start_heading"] = bool(
            np.isclose(start.get("target_yaw_rad", np.nan), target_yaw, atol=1e-9, rtol=0.)
            and np.allclose(actual_step[launch], expected_step[launch], atol=1e-9, rtol=0.))
    timing = manifest["plan"].get("toppquad")
    if timing is not None:
        checks["toppquad_model"] = bool(
            timing["solved"] and expected_dynamics(dynamics)
            and timing["dynamics_model"] == generic_quadx_model(dynamics)
        )
    if manifest["plan"].get("baseline"):
        experiment = manifest["plan"]["baseline"]["experiment_id"]
        checks["baseline_selection"] = (
            summary["config"]["curve_experiment"]["baseline_experiment_id"]
            == manifest["conditions"]["curve_experiment"]["baseline_experiment_id"] == experiment)
        checks["sample_magnitudes"] = all(
            np.allclose([row[key] for row in states], np.linalg.norm(vectors, axis=1), atol=1e-9, rtol=0.)
            for key, vectors in [
                ("speed_mps", [row["velocity_zup_mps"] for row in states]),
                ("acceleration_mps2", [row["acceleration_zup_mps2"] for row in states]),
                ("position_error_m", reference_positions - np.asarray([row["position_zup_m"] for row in states])),
            ])
    gains = manifest["conditions"].get("geometric_tracking")
    if gains:
        track = run_path(str(snapshots / "geometric_control.py"))["track_zup"]
        references = [curve.sample(np.minimum(time, curve.duration_s), order) for order in (0, 1, 2)]
        speed_end = time > curve.duration_s
        references[1][speed_end] = references[2][speed_end] = 0.
        checks["geometric_commands"] = len(commands) == len(states) and all(
            np.allclose(
                cmd["geometric"]["rpc_roll_pitch_yaw_throttle"],
                track(
                    row["position_zup_m"], row["velocity_zup_mps"], row["orientation_ned_xyzw"],
                    dict(p=references[0][i], v=references[1][i], a=references[2][i]),
                    np.deg2rad(cmd["yaw_command_deg"]), gains,
                )["rpc_roll_pitch_yaw_throttle"],
                rtol=0., atol=1e-8,
            )
            for i, (row, cmd) in enumerate(zip(states, commands))
        )
    if body_geometry:
        frozen_field = snapshots / "small_field.json"
        field_snapshot = read(frozen_field) if frozen_field.is_file() else {}
        if live_geometry:
            frozen_bounds = centered_vehicle_bounds(field_snapshot['vehicle_dimensions_m'])
        else:
            frozen_bounds = field_snapshot.get("vehicle_bounds_frd_m")
            if frozen_bounds is None:
                frozen_bounds = scaled_vehicle_bounds(summary["config"]["ue_visualization"])
        checks["vehicle_bounds_match_frozen_conditions"] = (
            rules["vehicle_bounds_frd_m"] == frozen_bounds
            == manifest["conditions"]["small_field"]["vehicle_bounds_frd_m"])
    if live_geometry:
        geometry_path = directory / 'vehicle_geometry.json'
        geometry = read(geometry_path) if geometry_path.is_file() else {}
        frozen = manifest['conditions'].get('small_field_pawn', {})
        collision = geometry.get('collision', {})
        actor = geometry.get('actor', '')
        pawn_class = collision.get('pawn_class', '')
        mesh = collision.get('mesh', '')
        faces = np.asarray(collision.get('ray_faces_cm', []), dtype=float)
        evidence = geometry.get('evidence', [])
        vehicle_name = summary['config']['airsim']['vehicle']
        checks['runtime_vehicle_geometry'] = bool(
            geometry.get('pid') == dynamics.get('pid')
            and geometry.get('actor_scale') == [1., 1., 1.]
            and geometry.get('dimensions_m') == rules['vehicle_dimensions_m']
            and all(geometry.get(key) == frozen.get(key)
                    for key in ('dimensions_m', 'collision', 'asset_sha256'))
            and collision.get('shape') == 'box' and collision.get('root') == 'BodyMesh'
            and mesh in geometry.get('asset_sha256', {})
            and pawn_class.removesuffix('_C') in geometry.get('asset_sha256', {})
            and faces.shape == (3, 2)
            and np.allclose(faces.T / 100., frozen_bounds, rtol=0., atol=.0001)
            and settings.get('Vehicles', {}).get(vehicle_name, {}).get('PawnPath') == SMALL_FIELD_PAWN_KEY
            and settings['Vehicles'][vehicle_name].get('EnableCollisions') is True
            and settings.get('PawnPaths', {}).get(SMALL_FIELD_PAWN_KEY, {}).get('PawnBP') == f"Class'{pawn_class}'"
            and actor.endswith(f':PersistentLevel.{vehicle_name}')
            and any(row.endswith(f"{pawn_class.rsplit('.', 1)[-1]} {actor}.RootComponent = BodyMesh")
                    for row in evidence)
            and any(row.endswith(f"StaticMeshComponent {actor}.BodyMesh.StaticMesh = StaticMesh'{mesh}'")
                    for row in evidence))
    if 'launch' in rules:
        field_frame = read(directory / 'field_frame.json')
        ground = field_frame.get('ground_start')
        takeoff = read(directory / 'takeoff.json')[0]
        launch_xy = np.asarray(rules['launch'][:2])
        checks['ground_launch'] = bool(
            ground and ground['contact'] == 'DC_CollisionFloor'
            and field_frame['launch_zup_m'] == rules['launch']
            and field_frame['reference_start_zup_m'] == rules['start']
            and ground['sim_timestamp_ns'] < clock[0]
            and all(np.linalg.norm(np.asarray(p)[:2] - launch_xy) <= limits[0]
                    for p in (ground['position_zup_m'], takeoff['position']))
            and all(np.linalg.norm(v) <= limits[1]
                    for v in (ground['velocity_zup_mps'], takeoff['velocity'])))
        received['measured_takeoff_zup_m'] = takeoff['position']
        if live_geometry and ground and 'impact_point_zup_m' in ground:
            # In an initial overlap UE can report an impact point inside the floor.
            # The six collision rays verify dimensions independently of this contact.
            received['ground_contact_zup_m'] = ground['impact_point_zup_m']
    if strict_speed:
        checks["all_phase_speed"] = (valid_speed_policy(rules) and received["speed_audit"]["passed"]
                                    and summary.get("protocol_revision") == SPEED_PROTOCOL_REVISION
                                    and manifest["conditions"].get("small_field") == rules)
    return dict(received, checks=checks, measured_start_ned_m=position_ned, reference=reference, metrics=metrics,
                condition_fingerprint=manifest["condition_fingerprint"],
                passed=all(checks.values()) and safe and summary["outcome"] == "COMPLETED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="+")
    args = parser.parse_args()
    reports = [audit_trial(path.resolve()) for path in args.run_directory]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    raise SystemExit(not all(row["passed"] for row in reports))
