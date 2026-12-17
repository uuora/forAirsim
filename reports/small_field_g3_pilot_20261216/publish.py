"""Recompute and publish the G3 pilot tables from the frozen plans and AirSim logs."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from dual_target_control.route_curve import decode_route
from pilot import GROUPS, HERE, ORIGINAL, ROUTE, batch, flight_phase, phase_sample, read

ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
LABELS = dict(g2="G2 · TOPPQuad", uniform="G2 · 等比例减速", local="G3 · 局部调速")
COLORS = dict(g2="#536783", uniform="#b55221", local="#087f78")
MIN_SPEED = .20


def vectors(rows, columns):
    return np.array([[float(row[key]) for key in columns] for row in rows])


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def turn_bands(refs, limit):
    anchors = np.asarray(refs["groups"]["g2"]["clock"]["anchors"])
    normal = np.asarray(refs["g2_normal_mps2"])
    inside = normal > limit
    transitions = np.flatnonzero(np.diff(inside))
    crossings = [anchors[i] + (anchors[i+1] - anchors[i]) *
                 (limit - normal[i]) / (normal[i+1] - normal[i]) for i in transitions]
    if inside[0] or inside[-1] or not crossings or len(crossings) % 2:
        raise ValueError("Expected complete interior turn bands")
    return list(zip(crossings[::2], crossings[1::2], strict=True))


def rmse(values):
    return float(np.sqrt(np.mean(values**2)))


def profiles(reference, phase):
    curve = decode_route(reference["plan"])
    clock = reference["clock"]
    anchors, times, rates = (np.asarray(clock[key]) for key in ("anchors", "times", "rates"))
    t = phase_sample(anchors, times, rates**2, phase)
    return (t, np.linalg.norm(curve.sample(t, 1), axis=1),
            np.linalg.norm(curve.sample(t, 2), axis=1))


def analyze(name, reference, entry, bands):
    path = Path(entry["run"])
    data_path = path / "states.csv"
    with data_path.open(encoding="utf-8-sig", newline="") as stream:
        states = list(csv.DictReader(stream))
    measured = vectors(states, ("px", "py", "pz"))
    position = vectors(states, ("qx", "qy", "qz"))
    measured_acceleration = vectors(states, ("ax", "ay", "az"))
    actual_speed = np.linalg.norm(vectors(states, ("vx", "vy", "vz")), axis=1)
    reference_velocity = vectors(states, ("qvx", "qvy", "qvz"))
    speed = np.linalg.norm(reference_velocity, axis=1)
    time = np.asarray([float(row["t_s"]) for row in states])
    phase = flight_phase(reference["clock"], time)
    unit = np.divide(reference_velocity, speed[:, None], out=np.zeros_like(reference_velocity),
                     where=speed[:, None] >= MIN_SPEED)
    error = measured - position
    total = np.linalg.norm(error, axis=1)
    signed = np.sum(error * unit, axis=1)
    transverse = np.linalg.norm(error - signed[:, None] * unit, axis=1)
    valid = speed >= MIN_SPEED
    if (not np.allclose(total, [float(row["position_error_m"]) for row in states], rtol=0, atol=1e-8)
            or not np.allclose(decode_route(reference["plan"]).sample(
                               np.minimum(time, reference["duration_s"])), position, rtol=0, atol=1e-8)):
        raise ValueError(f"Frozen reference or recorded errors disagree for {name}")

    turn_label = np.full(len(time), "", dtype=object)
    by_turn = []
    for index, (left, right) in enumerate(bands, 1):
        turn_label[(phase >= left) & (phase <= right)] = f"turn_{index}"
        checkpoints = np.linspace(left, right, 201)
        band_mask = (phase >= left) & (phase <= right)
        valid_phase = phase[valid]
        has_window = (np.all(valid[band_mask]) and valid_phase.size > 1
                      and left >= valid_phase[0] and right <= valid_phase[-1])
        cross = rmse(np.interp(checkpoints, valid_phase, transverse[valid])) if has_window else None
        by_turn.append(dict(group=name, turn=index, phase_start=left, phase_end=right,
                            telemetry_samples=int(band_mask.sum()), transverse_rmse_m=cross))

    processed = []
    for i, row in enumerate(states):
        processed.append(dict(row, path_phase=float(phase[i]), reference_speed_mps=float(speed[i]),
                              along_error_m=float(signed[i]) if valid[i] else None,
                              transverse_error_m=float(transverse[i]) if valid[i] else None,
                              turn_region=turn_label[i]))
    write_csv(f"data/{name}_telemetry.csv", processed)

    events = read(path / "preparation.json")["events"]
    event_time = {event["stage"]: event["host_monotonic_s"] for event in events}
    prep = (event_time["SETTLING_ARRIVED"] - event_time["SETTLING_STARTED"]
            if "SETTLING_ARRIVED" in event_time else None)
    if entry.get("audit", {}).get("passed"):
        disposition = "通过"
    else:
        failed = [key for key, passed in entry.get("audit", {}).get("checks", {}).items() if not passed]
        disposition = entry.get("runtime_error") or entry.get("audit", {}).get("error") or "、".join(failed) or entry["status"]
    metrics = entry["audit"]["metrics"]
    terminal = metrics["terminal_hold"]
    result = dict(group=name, outcome=disposition, reference_s=reference["duration_s"], preparation_s=prep,
                  tracking_s=metrics["tracking_time_s"], command_to_landed_wall_s=entry.get("command_to_landed_s"),
                  position_rmse_m=metrics["rmse_position_m"], along_rmse_m=rmse(signed[valid]),
                  transverse_rmse_m=rmse(transverse[valid]),
                  terminal_error_m=terminal["reference_end_position_error_m"],
                  terminal_speed_mps=terminal["reference_end_speed_mps"],
                  peak_tilt_deg=metrics["peak_tilt_deg"], max_gap_s=metrics["max_sample_gap_s"],
                  samples=len(time), projected_samples=int(valid.sum()), safe_landing=entry["safe_landing"],
                  fingerprint=entry["fingerprint"])
    waypoints = [dict(group=name, waypoint=f"W{point['index']+1}", **point)
                 for point in metrics["waypoint_results"]]
    playback = dict(time=time.tolist(), actual=measured.tolist(), reference=position.tolist(),
                    speed=actual_speed.tolist(), acceleration=np.linalg.norm(measured_acceleration, axis=1).tolist(),
                    position_error=total.tolist(), phase=phase.tolist(),
                    along=[float(value) if keep else None for value, keep in zip(signed, valid, strict=True)],
                    transverse=[float(value) if keep else None for value, keep in zip(transverse, valid, strict=True)])
    provenance = dict(group=name, log=str(path), states_sha256=batch.digest(data_path),
                      manifest_sha256=batch.digest(path / "live_manifest.json"))
    return result, by_turn, waypoints, playback, provenance


def table(headers, rows):
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    header = "".join(f"<th scope='col'>{escape(label)}</th>" for label in headers)
    return "<div class='table-wrap'><table><thead><tr>" + header + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"


def fmt(value, digits=3, multiplier=1):
    return "—" if value is None else f"{value * multiplier:.{digits}f}"


def main(folder):
    refs = read(folder / "references.json")
    campaign = read(folder / "campaign.json")
    bands = turn_bands(refs, refs["parameters"]["normal_trigger_mps2"])
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    summary, turns, waypoints, scene, preflight, profiles_csv, provenance = [], [], [], [], [], [], []
    end = refs["groups"]["g2"]["clock"]["anchors"][-1]
    phase = np.linspace(0, end, 1001)
    limits = refs["groups"]["g2"]["plan"]["route"]["small_field"]

    for name in GROUPS:
        ref = refs["groups"][name]
        entry = campaign["results"][name][-1]
        result, by_turn, points, playback, source = analyze(name, ref, entry, bands)
        t, speed, acc = profiles(ref, phase)
        summary.append(result)
        turns.extend(by_turn)
        waypoints.extend(points)
        provenance.append(source)
        preflight.append(dict(group=name, reference_s=ref["duration_s"], **ref["checks"],
                              geometry_error_m=ref["geometry_error_m"]))
        profiles_csv.extend(dict(group=name, path_phase=s, reference_time_s=x, reference_speed_mps=v,
                                 reference_accel_mps2=a) for s, x, v, a in zip(phase, t, speed, acc, strict=True))
        scene.append(dict(id=name, label=LABELS[name], color=COLORS[name], **playback,
                          profile_speed=speed.tolist(), profile_accel=acc.tolist()))
    if len({row["fingerprint"] for row in summary}) != 1:
        raise ValueError("Execution conditions differ across groups")

    write_csv("data/分组汇总.csv", summary)
    write_csv("data/航点验收.csv", [{key: value for key, value in row.items() if key != "point"} for row in waypoints])
    write_csv("data/弯道横向误差.csv", turns)
    write_csv("data/参考预检.csv", preflight)
    write_csv("data/参考速度加速度.csv", profiles_csv)
    batch.write(OUT / "data" / "来源与计算.json", dict(
        refs_sha256=batch.digest(folder / "references.json"), campaign_sha256=batch.digest(folder / "campaign.json"),
        upstream=refs["upstream"], parameters=refs["parameters"], g2_archive_source=refs["source"],
        g2_archived_retiming_wall_s=refs["g2_archived_retiming_wall_s"],
        local_construction_wall_s=refs["local_construction_wall_s"], input_run_data=provenance,
        metric_definition=dict(min_reference_speed_mps=MIN_SPEED, turn_definition="G2 reference normal acceleration > 1.0 m/s²",
                               turn_metric="RMSE on 201 evenly spaced samples of the common path phase per band")))
    for filename in ("references.json", "campaign.json"):
        copyfile(folder / filename, OUT / "data" / filename)
    invalid = folder / "campaign_incorrect_waypoint_config.json"
    invalid_link = ""
    if invalid.is_file():
        copyfile(invalid, OUT / "data" / invalid.name)
        invalid_link = f'<a href="data/{invalid.name}">首轮航点配置不匹配回执</a>'
    copyfile(ROOT / "outputs" / ORIGINAL.name / "plotly.min.js", OUT / "plotly.min.js")
    copyfile(ROOT / "outputs" / ORIGINAL.name / "open-report.cmd", OUT / "open-report.cmd")

    passing = sum(result["outcome"] == "通过" for result in summary)
    summary_table = table(
        ("组别", "审计", "参考 (s)", "准备 (s)", "跟踪 (s)", "指令至落地 (s)",
         "位置 RMSE (cm)", "横向 RMSE (cm)", "终点误差 (cm)", "终点速度 (m/s)"),
        [(LABELS[r["group"]], r["outcome"], fmt(r["reference_s"]), fmt(r["preparation_s"]),
          fmt(r["tracking_s"]), fmt(r["command_to_landed_wall_s"]), fmt(r["position_rmse_m"], 2, 100),
          fmt(r["transverse_rmse_m"], 2, 100), fmt(r["terminal_error_m"], 2, 100),
          fmt(r["terminal_speed_mps"])) for r in summary])
    results_table = table(("组别", *[f"弯道 {idx} 横向 RMSE (cm)" for idx in range(1, len(bands)+1)],
                           "W1 最近距离 (cm)", "W2 最近距离 (cm)", "W3 最近距离 (cm)"),
                          [(LABELS[name], *[fmt(turn["transverse_rmse_m"], 2, 100) for turn in turns if turn["group"] == name],
                            *[fmt(point["minimum_distance_m"], 2, 100) for point in waypoints if point["group"] == name])
                           for name in GROUPS])
    local, uniform = summary[2], summary[1]
    combined = []
    for name in GROUPS:
        values = [row["transverse_rmse_m"] for row in turns if row["group"] == name]
        combined.append(float(np.sqrt(np.mean(np.square(values)))) if None not in values else None)
    comparison = ""
    if uniform["outcome"] == local["outcome"] == "通过" and all(value is not None for value in combined):
        change = (combined[2] - combined[1]) * 100
        action = "降低" if change < 0 else "增加"
        comparison = (f"同为 {local['reference_s']:.3f} s 时，G3 的弯道等权横向 RMSE 为 "
                      f"{combined[2]*100:.2f} cm，较等比例减速的 {combined[1]*100:.2f} cm "
                      f"{action} {abs(change):.2f} cm。单条路线各飞一次。")
    payload = dict(scene=scene, points=[limits["start"], *limits["waypoints"]],
                   phase=(phase/end*100).tolist(), phase_end=end,
                   bands=[[a/end*100, b/end*100] for a, b in bands])
    page = (HERE / "report.html").read_text(encoding="utf-8")
    for key, value in dict(DATA=json.dumps(payload, allow_nan=False, separators=(",", ":")),
                           SUMMARY=summary_table, TURNS=results_table, RESULT=comparison,
                           PASS=f"{passing}/{len(summary)} 组通过", ROUTE=refs["route"], INVALID=invalid_link,
                           PLAN=f"存档 G2 重计时 {refs['g2_archived_retiming_wall_s']:.3f} s。本次复用该冻结解。"
                                f"局部和等比例时钟构造用时 {refs['local_construction_wall_s']:.3f} s。",
                           CORRECTION=f"{(refs['parameters']['rollup_correction'] - 1)*100:.2f}%").items():
        page = page.replace(f"@@{key}@@", value)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    result = dict(route=refs["route"], summary=summary, turns=turns, combined_turns_m=combined)
    batch.write(OUT / "data" / "results.json", result)
    print(refs["route"], passing, combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", default=ROUTE, choices=(ROUTE, "random-3via-07", "random-3via-02"))
    args = parser.parse_args()
    folder = HERE if args.route == ROUTE else HERE / args.route
    OUT /= args.route
    main(folder)
