"""Prepare and run matched SmallField comparisons for the unified G4 planner."""

import argparse
from contextlib import contextmanager
import csv
from html import escape
import json
import msvcrt
from pathlib import Path
from time import perf_counter

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from fast_panel import configuration
from improved_toppquad import (
    DEFAULT_RESPONSE, _JointPlanning, _improve_reference, _passes_preflight,
    _validate_base_path, original_retime_plan,
)
from run_g4_ablation import BATCH, ROOT, execute, ready_config, batch_module
from run_g4_b import load_model
from run_g4_final import provenance, read_json, store, trajectory_id
from trajectory_research.baselines import METHODS, build_plans
from verify_g4_c import measure


ARMS = {"baseline": "基线原计时", "toppquad": "原版 TOPPQuad", "g4": "G4 改进 TOPPQuad"}
PILOT = ROOT / "outputs/g4_cross_baseline"
PARENTS = ROOT / "reports/g4_formal_20261223/parent"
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


def preflight(plan, planner):
    curve = decode_route(plan)
    ref = planner.reforecast(dict(plan=plan, duration_s=curve.duration_s,
                                  checks=reference_checks(curve), predicted={}))
    ref["preflight_status"] = "ready" if _passes_preflight(ref) else "preflight_rejected"
    return ref


def references(base, model, response, frozen=None):
    planner = _JointPlanning(dict(base=base, dynamics_model=model), response, 0.)
    refs = {"baseline": preflight(base, planner)}
    try:
        _validate_base_path(base, model)
        start = perf_counter()
        original = frozen["toppquad"] if frozen else original_retime_plan(base, model)
    except (ValueError, RuntimeError) as error:
        refs.update(toppquad=dict(preflight_status="planning_failed", error=str(error)),
                    g4=dict(preflight_status="not_planned", error="原版 TOPPQuad 未生成参考"))
        return refs
    refs["toppquad"] = preflight(original, planner)
    try:
        plan = frozen["g4"] if frozen else _improve_reference(base, original, model, response, start)
        refs["g4"] = preflight(plan, planner)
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
        field = parent["base"]["route"]["small_field"]
        model = parent["dynamics_model"]
        bases = None if pilot else build_plans(field, name, parent["base"]["route"]["seed"], require_feasible=False)
        for method in METHODS:
            frozen = {arm: read_json(PILOT / f"{method}-{arm}.json") for arm in ARMS} if pilot else None
            refs = references(frozen["baseline"] if pilot else bases[method], model, response, frozen)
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
    (folder / "design.sha256").write_text(provenance(path)["sha256"], encoding="ascii")


def checked(folder):
    path = folder / "design.json"
    digest = provenance(path)["sha256"]
    if digest != (folder / "design.sha256").read_text(encoding="ascii"):
        raise ValueError("冻结设计已改变")
    study = read_json(path)
    for mark in study["sources"] + study["inputs"]:
        if provenance(ROOT / mark["path"]) != mark:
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


def report(folder, study, digest):
    ledger = folder / "campaign.json"
    book = read_json(ledger) if ledger.exists() else dict(results={})
    if ledger.exists() and book["design_sha256"] != digest:
        raise ValueError("执行账本与冻结设计不匹配")
    rows, tables = [], {}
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
            measured = measure(Path(run), ref if source == arm else task["references"][source], last) if status == "passed" else {}
            prediction = ref.get("predicted", {})
            row = dict(route=task["route"], method=METHODS[task["method"]], arm=label,
                       status=status, source=source, run=run, condition=measured.get("condition"),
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
        + "".join(blocks), encoding="utf-8")
    print(json.dumps({status: sum(r["status"] == status for r in rows)
                      for status in sorted({r["status"] for r in rows})}, ensure_ascii=True))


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
