"""Prepare and run matched SmallField comparisons for the unified G4 planner."""

import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
from html import escape
import json
import msvcrt
from pathlib import Path
from time import perf_counter

import run_g4_ablation as runner
from audit_small_field import audit_trial
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from improved_toppquad import (
    DEFAULT_RESPONSE, _improve_reference, _passes_preflight,
    _validate_base_path, original_retime_plan,
)
from run_g4_ablation import BATCH, ROOT, ready_config, batch_module
from run_g4_b import load_model
from run_g4_final import provenance, read_json, store, trajectory_id
from trajectory_research.baselines import METHODS, build_plans
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_field_guard import clearances, field_guard
from verify_g4_c import measure


ARMS = {"baseline": "基线原计时", "toppquad": "原版 TOPPQuad", "g4": "G4 改进 TOPPQuad"}
PILOT = ROOT / "outputs/g4_cross_baseline"
PARENTS = ROOT / "reports/g4_formal_20261223/parent"
FIRST_PILOT = "0226e45287cf99d4cda4c131b2066099ab92a08d76cfed28e106de2934450232"
SOURCE_FILES = (
    Path(__file__).resolve(), ROOT / "python/improved_toppquad.py",
    ROOT / "python/run_g4_ablation.py", ROOT / "python/verify_g4_c.py",
    BATCH / "run.py", ROOT / "configs/small_field.json", DEFAULT_RESPONSE / "response.json",
)


@contextmanager
def campaign_lock(folder):
    with (folder / "campaign.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError("此目录已有批次正在运行") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def preflight(plan, forecast):
    curve = decode_route(plan)
    predicted, state, _ = forecast.predict(curve, return_states=True)
    position = state[:, :3] * [1., 1., -1.]
    bounds = curve.spec["small_field"]["bounds_zup_m"]
    faces = clearances(position.min(axis=0), position.max(axis=0), bounds)
    ref = dict(plan=plan, duration_s=curve.duration_s, checks=reference_checks(curve),
               predicted=predicted, field=dict(field_guard(faces, 0.), clearances_m=faces))
    ref["preflight_status"] = "ready" if _passes_preflight(ref) else "preflight_rejected"
    return ref


def references(base, model, response, frozen=None):
    forecast = AttitudeForecast(response, model)
    refs = {"baseline": preflight(base, forecast)}
    try:
        start = perf_counter()
        original = frozen["toppquad"] if frozen else original_retime_plan(base, model)
        refs["toppquad"] = preflight(original, forecast)
    except (ValueError, RuntimeError) as error:
        refs.update(toppquad=dict(preflight_status="planning_failed", error=str(error)),
                    g4=dict(preflight_status="not_planned", error="原版 TOPPQuad 未生成参考"))
        return refs
    try:
        _validate_base_path(base, model)
        plan = frozen["g4"] if frozen else _improve_reference(base, original, model, response, start)
        refs["g4"] = preflight(plan, forecast)
    except (ValueError, RuntimeError) as error:
        refs["g4"] = dict(preflight_status="planning_failed", error=str(error))
    return refs


def prepare(folder, parents, pilot):
    path = folder / "design.json"
    if path.exists():
        raise ValueError("该目录已有冻结设计，使用 check、fly 或 report")
    response = load_model(DEFAULT_RESPONSE)
    study = dict(routes={}, sources=[provenance(p) for p in SOURCE_FILES],
                 inputs=[provenance(p) for p in parents], pilot=pilot)
    for parent_path in parents:
        parent = read_json(parent_path)
        name = parent_path.stem
        model = parent["dynamics_model"]
        geometry_error = None
        if not pilot:
            try:
                base_route = parent["base"]["route"]
                bases = build_plans(base_route["small_field"], name, base_route["seed"], require_feasible=False)
            except (KeyError, ValueError, RuntimeError) as error:
                geometry_error = str(error)
        for method in METHODS:
            frozen = {arm: read_json(PILOT / f"{method}-{arm}.json") for arm in ARMS} if pilot else None
            if geometry_error is not None:
                refs = {arm: dict(preflight_status="geometry_failed", error=geometry_error) for arm in ARMS}
            else:
                base = frozen["baseline"] if pilot else bases[method]
                try:
                    refs = references(base, model, response, frozen)
                except (ValueError, RuntimeError) as error:
                    refs = {arm: dict(preflight_status="planning_failed", error=str(error)) for arm in ARMS}
            key = f"{name}__{method}"
            order = list(ARMS)
            if not pilot:
                offset = len(study["routes"]) % len(order)
                order = order[offset:] + order[:offset]
            reuse = {}
            if "plan" in refs["g4"] and trajectory_id(refs["g4"]) == trajectory_id(refs["toppquad"]):
                if refs["g4"]["preflight_status"] != refs["toppquad"]["preflight_status"]:
                    raise ValueError("相同参考的预检结果不一致")
                order.remove("g4")
                reuse["g4"] = "toppquad"
            study["routes"][key] = dict(route=name, method=method, references=refs, order=order,
                                        reuse=reuse, model=model)
            print(key, {arm: ref["preflight_status"] for arm, ref in refs.items()}, flush=True)
    store(path, study)
    (folder / "design.sha256").write_text(sha256(path.read_bytes()).hexdigest(), encoding="ascii")


def checked(folder):
    path = folder / "design.json"
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != (folder / "design.sha256").read_text(encoding="ascii"):
        raise ValueError("冻结设计已改变")
    study = read_json(path)
    for mark in study["sources"] + study["inputs"]:
        source = ROOT / mark["path"]
        if digest == FIRST_PILOT and source == Path(__file__).resolve():
            source = folder / "pilot_runner_source.py"
        if sha256(source.read_bytes()).hexdigest() != mark["sha256"]:
            raise ValueError("冻结输入或源码已改变 " + mark["path"])
    batch = batch_module()
    for task in study["routes"].values():
        for arm, ref in task["references"].items():
            if ref["preflight_status"] == "ready":
                ready_config(batch, ref)
            if "plan" in ref and "plan" in task["references"]["baseline"]:
                base = task["references"]["baseline"]["plan"]
                if ref["plan"]["route"] != base["route"]:
                    raise ValueError("同一对比行的任务设置不一致")
    return study, digest


def execute(folder, study, digest, limit):
    def make_batch():
        batch = batch_module()
        fly = batch.fly

        def fly_frozen_plan(config, model, task_key, plan, row):
            route = study["routes"][task_key]["route"]
            if plan["baseline"]["experiment_id"] != route:
                raise ValueError("冻结轨迹的航线编号与调度不一致")
            return fly(config, model, route, plan, row)

        batch.fly = fly_frozen_plan
        return batch

    original = runner.batch_module
    runner.batch_module = make_batch
    try:
        runner.execute(folder, study, digest, limit)
    finally:
        runner.batch_module = original


def measure_pilot_alias(key, task, ref, last):
    """Reaudit the original pilot against its frozen task-key to route mapping."""
    if last["status"] != "tracking_failed" or not last.get("run"):
        return None
    run = Path(last["run"])
    audit = audit_trial(run)
    if {k for k, ok in audit.get("checks", {}).items() if not ok} != {"baseline_selection"}:
        return None
    manifest = read_json(run / "live_manifest.json")
    config = read_json(run / "config.json")
    if (key != f'{task["route"]}__{task["method"]}' or
            ref["plan"]["baseline"]["experiment_id"] != task["route"] or
            any(section["curve_experiment"]["baseline_experiment_id"] != key
                for section in (config, manifest["conditions"]))):
        raise ValueError("联调航线编号与冻结配对关系不一致")
    effective = dict(last, audit=dict(audit, passed=True))
    return measure(run, ref, effective)


def report(folder, study, digest):
    ledger = folder / "campaign.json"
    book = read_json(ledger) if ledger.exists() else dict(results={})
    if ledger.exists() and book["design_sha256"] != digest:
        raise ValueError("执行账本与冻结设计不匹配")
    rows, tables, pairs = [], {}, []
    for key, task in study["routes"].items():
        current = {}
        for arm, label in ARMS.items():
            ref = task["references"][arm]
            source = task["reuse"].get(arm, arm)
            entry = book["results"].get(f"{key}/{source}", {})
            last = next(iter(entry.get("attempts", [])[-1:]), {})
            status = entry.get("status", "pending" if ref["preflight_status"] == "ready"
                               else ref["preflight_status"])
            run = last.get("run")
            executed_ref = task["references"][source]
            measured = {}
            if status == "passed":
                measured = measure(Path(run), executed_ref, last)
            elif digest == FIRST_PILOT and status == "tracking_failed":
                measured = measure_pilot_alias(key, task, executed_ref, last) or {}
                if measured:
                    status = ("passed" if measured["confirm_s"] is not None and measured["reexit"] is False
                              else "not_confirmed")
            prediction = ref.get("predicted", {})
            row = dict(route=task["route"], method=METHODS[task["method"]], arm=label,
                       status=status, recorded_status=entry.get("status"), source=source, run=run,
                       condition=measured.get("condition"),
                       reference_s=ref.get("duration_s"), predicted_confirm_s=prediction.get("confirm_s"),
                       predicted_p95_m=prediction.get("p95_m"), confirm_s=measured.get("confirm_s"),
                       p95_m=measured.get("p95_m"), rmse_m=measured.get("rmse_m"),
                       peak_m=measured.get("peak_m"), max_gap_s=measured.get("max_gap_s"),
                       reason=ref.get("error") or last.get("runtime_error") or last.get("audit_error"))
            rows.append(row)
            current[arm] = row
        conditions = {r["condition"] for r in current.values() if r["condition"]}
        if len(conditions) > 1:
            raise ValueError("配对执行条件不一致 " + key)
        original, improved = current["toppquad"], current["g4"]
        if original["status"] == improved["status"] == "passed":
            pairs.append(dict(route=task["route"], method=original["method"],
                              reused=improved["source"] != "g4",
                              settling_saved_s=original["confirm_s"] - improved["confirm_s"],
                              p95_saved_m=original["p95_m"] - improved["p95_m"],
                              original_run=original["run"], improved_run=improved["run"]))
        tables.setdefault(task["route"], []).append(current)
    with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    blocks = []
    for name, group in tables.items():
        header = "".join(f"<th>{escape(label)}</th>" for label in ARMS.values())
        body = []
        for items in group:
            cells = []
            for row in items.values():
                value = (f'{row["confirm_s"]:.3f} s / {100 * row["p95_m"]:.2f} cm'
                         if row["confirm_s"] is not None else "—")
                tag = row["status"] + (f' · 复用 {ARMS[row["source"]]}' if
                                       row["source"] == "toppquad" and row["arm"] == ARMS["g4"] else "")
                cells.append(f"<td>{value}<br><small>{escape(tag)}</small></td>")
            body.append(f'<tr><th>{escape(items["baseline"]["method"])}</th>{"".join(cells)}</tr>')
        blocks.append(f"<h2>{escape(name)}</h2><table><thead><tr><th>路径基线</th>{header}"
                      f'</tr></thead><tbody>{"".join(body)}</tbody></table>')
    (folder / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>G4 仿真配对对比</title>'
        '<style>body{font:16px system-ui;margin:3rem auto;max-width:67rem;padding:0 1rem;color:#183049}'
        'table{border-collapse:collapse;width:100%}th,td{padding:1rem;border-bottom:1px solid #dbe3ed;text-align:left}'
        'thead{background:#e9f0f8}small{color:#4c6179}</style><h1>G4 仿真配对对比</h1>'
        '<p>单元格显示实测停稳确认时间和正交位置误差 P95。<a href="comparison.csv">下载 CSV</a></p>'
        + ('<p>首批联调按冻结的调度键与航线编号映射复核，CSV 保留原始账本状态。</p>'
           if digest == FIRST_PILOT else "")
        + "".join(blocks), encoding="utf-8")
    counts = {status: sum(r["status"] == status for r in rows)
              for status in sorted({r["status"] for r in rows})}
    store(folder / "summary.json", dict(design_sha256=digest, requested=len(rows), counts=counts,
                                        finished=bool(book.get("finished")), comparisons=pairs))
    print(json.dumps(counts, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "fly", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Use the 12 already verified offline plans")
    parser.add_argument("--route", action="append", default=[], help="Frozen parent route ID")
    parser.add_argument("--airsim", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.airsim != (args.action == "fly"):
        parser.error("fly requires --airsim")
    if args.action == "prepare" and args.pilot == bool(args.route):
        parser.error("prepare requires --pilot or one or more --route arguments")
    if args.action != "prepare" and (args.pilot or args.route):
        parser.error("--pilot and --route are for prepare")
    if args.limit is not None and (args.action != "fly" or args.limit < 1):
        parser.error("--limit requires fly and a positive count")
    if len(args.route) != len(set(args.route)):
        parser.error("Duplicate route IDs")
    valid = {p.stem: p for p in PARENTS.glob("final-*.json")}
    names = ["final-3via-01"] if args.pilot else args.route
    if set(names) - valid.keys():
        parser.error("Unknown frozen parent route ID")
    folder = args.folder.resolve()
    if args.action == "prepare":
        folder.mkdir(parents=True, exist_ok=True)
    with campaign_lock(folder):
        if args.action == "prepare":
            prepare(folder, [valid[name] for name in names], args.pilot)
        study, digest = checked(folder)
        if args.action == "fly":
            try:
                execute(folder, study, digest, args.limit)
            finally:
                report(folder, study, digest)
        elif args.action == "report":
            report(folder, study, digest)
        else:
            print("Checked", len(study["routes"]), "path groups", digest)


if __name__ == "__main__":
    main()
