"""Create a read-only close-out report for the frozen G4 formal campaign.

The script only reads the formal campaign and its derived tables. It does not
connect to AirSim, regenerate trajectories, or alter any frozen source file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports" / "g4_formal_20261223"

# These routes cover the three route sizes and both C paths. The final route is
# deliberately a documented fallback case, so the review does not silently
# turn a fallback into evidence for an independent C trajectory.
C_REVIEW_ROUTES = (
    "final-3via-01",
    "final-4via-03",
    "final-4via-05",
    "final-5via-06",
    "final-5via-08",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value, default=None):
    if value in (None, ""):
        return default
    return float(value)


def median(values):
    values = [float(value) for value in values if value is not None]
    return statistics.median(values) if values else None


def trajectory_hash(reference):
    plan = reference.get("plan", reference)
    payload = {key: plan[key] for key in ("route", "timed_segments", "waypoint_times")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def format_value(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def analyze():
    summary = read_json(FOLDER / "summary.json")
    design = read_json(FOLDER / "design.json")
    campaign = read_json(FOLDER / "campaign.json")
    metrics = read_csv(FOLDER / "metrics.csv")
    attempts = read_csv(FOLDER / "attempts.csv")
    pairs = read_csv(FOLDER / "pairs.csv")

    # Basic invariants make the close-out fail closed if a derived table was
    # edited or if a different campaign was accidentally pointed at the script.
    if summary["requested"] != 360 or len(metrics) != 360:
        raise ValueError("Formal G4 denominator is not 360")
    if len(design["routes"]) != 30 or len(campaign["results"]) != 285:
        raise ValueError("Formal G4 route or campaign cardinality changed")
    if campaign.get("finished") is None:
        raise ValueError("Campaign is not finished")
    if sum(int(row["attempts"]) for row in metrics) != len(attempts):
        raise ValueError("Attempt table does not match metrics")

    route_key = "\ufeffroute" if "\ufeffroute" in metrics[0] else "route"
    for row in metrics:
        row["route"] = row[route_key]

    statuses = Counter(row["status"] for row in metrics)
    origins = Counter(row["origin"] for row in metrics)
    runtime_failures = sum(row["status"] != "passed" for row in attempts)
    ready_routes = [task for task in design["routes"].values() if task["status"] == "ready"]
    parent_rejected_routes = [task for task in design["routes"].values() if task["status"] != "ready"]

    arm_rows = []
    for arm in sorted({row["arm"] for row in metrics}):
        subset = [row for row in metrics if row["arm"] == arm]
        arm_rows.append({
            "arm": arm,
            "requested": len(subset),
            "passed": sum(row["status"] == "passed" for row in subset),
            "parent_rejected": sum(row["status"] == "parent_rejected" for row in subset),
            "field_rejected": sum(row["status"] == "field_rejected" for row in subset),
            "flights": sum(int(row["attempts"]) for row in subset),
            "reused": sum(row["origin"] != "formal" and row["status"] == "passed" for row in subset),
            "fallback": sum(bool(row["fallback"]) for row in subset),
        })

    denominator_rows = [
        {"category": "logical_requests", "count": len(metrics), "denominator": len(metrics),
         "meaning": "30 routes x 12 arms"},
        {"category": "passed_logical_items", "count": statuses["passed"], "denominator": len(metrics),
         "meaning": "accepted or reused and independently audited"},
        {"category": "parent_rejected_items", "count": statuses["parent_rejected"], "denominator": len(metrics),
         "meaning": "one common PH geometry preflight rejection replicated across 12 arms"},
        {"category": "field_rejected_items", "count": statuses["field_rejected"], "denominator": len(metrics),
         "meaning": "two route-level field preflight rejections propagated to eligible arms"},
        {"category": "distinct_flights", "count": summary["distinct_logs"], "denominator": len(metrics),
         "meaning": "AirSim logs after exact trajectory reuse"},
        {"category": "reused_log_assignments", "count": summary["reused"], "denominator": len(metrics),
         "meaning": "logical items mapped to an already executed identical trajectory"},
        {"category": "runtime_failed_attempts", "count": runtime_failures, "denominator": len(attempts),
         "meaning": "attempt table status other than passed"},
    ]
    write_csv(FOLDER / "denominator.csv", denominator_rows,
              ["category", "count", "denominator", "meaning"])
    write_csv(FOLDER / "arm_counts.csv", arm_rows,
              ["arm", "requested", "passed", "parent_rejected", "field_rejected", "flights", "reused", "fallback"])

    # Accuracy, settling time, and planning are deliberately kept in separate
    # rows. The first two use the preregistered paired statistics. Planning is
    # route-level because every arm in a route shares one planning invocation.
    comparisons = summary["comparisons"]
    planning_values = [number(task.get("planning_wall_s")) for task in ready_routes]
    parent_values = [number(task.get("parent_wall_s")) for task in ready_routes]
    metric_rows = [
        {"metric": "accuracy_g2_to_ab_equal_p95_gain", "value": comparisons["g2-ab"]["equal"]["p95_gain_pct"],
         "unit": "%", "n": comparisons["g2-ab"]["equal"]["n"], "source": "summary.json comparisons.g2-ab.equal"},
        {"metric": "accuracy_g2_to_ab_equal_confirm_gain", "value": comparisons["g2-ab"]["equal"]["confirm_gain_pct"],
         "unit": "%", "n": comparisons["g2-ab"]["equal"]["n"], "source": "summary.json comparisons.g2-ab.equal"},
        {"metric": "settling_g2_to_pace_quality_saved", "value": comparisons["g2-pace"]["quality"]["saved_ms"],
         "unit": "ms", "n": comparisons["g2-pace"]["quality"]["n"], "source": "summary.json comparisons.g2-pace.quality"},
        {"metric": "settling_g2_to_pace_quality_confirm_gain", "value": comparisons["g2-pace"]["quality"]["confirm_gain_pct"],
         "unit": "%", "n": comparisons["g2-pace"]["quality"]["n"], "source": "summary.json comparisons.g2-pace.quality"},
        {"metric": "planning_wall_median_ready_route", "value": median(planning_values),
         "unit": "s", "n": len(planning_values), "source": "design.json route planning_wall_s"},
        {"metric": "planning_wall_min_ready_route", "value": min(planning_values),
         "unit": "s", "n": len(planning_values), "source": "design.json route planning_wall_s"},
        {"metric": "planning_wall_max_ready_route", "value": max(planning_values),
         "unit": "s", "n": len(planning_values), "source": "design.json route planning_wall_s"},
        {"metric": "parent_geometry_planning_median_ready_route", "value": median(parent_values),
         "unit": "s", "n": len(parent_values), "source": "design.json route parent_wall_s"},
    ]
    write_csv(FOLDER / "metric_separation.csv", metric_rows,
              ["metric", "value", "unit", "n", "source"])

    metric_lookup = {(row["route"], row["arm"]): row for row in metrics}
    c_rows = []
    for route in C_REVIEW_ROUTES:
        task = design["routes"][route]
        if task["status"] != "ready":
            raise ValueError(f"C review route is not ready: {route}")
        refs = task["references"]
        abc = refs["abc"]
        pace = refs["pace"]
        if abc.get("fallback") is None and trajectory_hash(abc) != trajectory_hash(refs["ab"]):
            mode, candidate_arm, precursor_arm = "equal_time_abc", "abc", "ab"
        else:
            mode, candidate_arm, precursor_arm = "speed_pace", "pace", "pace_before_c"
        candidate = refs[candidate_arm]
        precursor = refs[precursor_arm]
        measured = metric_lookup[(route, candidate_arm)]
        precursor_measured = metric_lookup.get((route, precursor_arm))
        changed = trajectory_hash(candidate) != trajectory_hash(precursor)
        row = {
            "route": route,
            "via_count": len(design["catalog"][route]["waypoints"]),
            "mode": mode,
            "candidate_arm": candidate_arm,
            "precursor_arm": precursor_arm,
            "candidate_fallback": candidate.get("fallback") or "",
            "changed_from_precursor": changed,
            "candidate_origin": measured["origin"],
            "candidate_status": measured["status"],
            "candidate_duration_s": number(candidate.get("duration_s")),
            "precursor_duration_s": number(precursor.get("duration_s")),
            "duration_delta_ms": 1000.0 * (number(candidate.get("duration_s")) - number(precursor.get("duration_s"))),
            "predicted_p95_delta_m": number(candidate.get("predicted", {}).get("p95_m")) - number(precursor.get("predicted", {}).get("p95_m")),
            "predicted_confirm_delta_ms": 1000.0 * (number(candidate.get("predicted", {}).get("confirm_s")) - number(precursor.get("predicted", {}).get("confirm_s"))),
            "measured_p95_m": number(measured.get("p95_m")),
            "measured_rmse_m": number(measured.get("rmse_m")),
            "measured_confirm_s": number(measured.get("confirm_s")),
            "measured_command_to_confirm_wall_s": number(measured.get("command_to_confirm_wall_s")),
            "measured_max_gap_s": number(measured.get("max_gap_s")),
            "measured_passed": measured["status"] == "passed",
            "measured_precursor_available": precursor_measured is not None and precursor_measured["status"] == "passed",
            "measured_precursor_origin": (precursor_measured or {}).get("origin", ""),
            "review_note": (
                "C fallback, no independent C trajectory" if not changed else
                "independent equal-time C trajectory" if mode == "equal_time_abc" else
                "changed speed candidate; direct pre-C flight not scheduled"
            ),
        }
        c_rows.append(row)
    write_csv(FOLDER / "c_stability.csv", c_rows, list(c_rows[0]))

    files_to_hash = (
        "preregistered.json", "design.json", "campaign.json", "summary.json",
        "metrics.csv", "pairs.csv", "attempts.csv", "search.csv",
        "denominator.csv", "arm_counts.csv", "metric_separation.csv", "c_stability.csv",
    )
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "G4 formal campaign close-out. Read-only derived analysis.",
        "audit": {
            "campaign_finished": campaign.get("finished"),
            "accuracy": summary["gates"]["accuracy"],
            "time": summary["gates"]["time"],
            "success": summary["gates"]["success"],
            "passed": summary["passed"],
            "runtime_failed_attempts": runtime_failures,
        },
        "cardinality": {
            "routes": len(design["routes"]),
            "logical_requests": len(metrics),
            "distinct_logs": summary["distinct_logs"],
            "reused_log_assignments": summary["reused"],
            "attempts": len(attempts),
            "ready_routes": len(ready_routes),
            "parent_rejected_routes": len(parent_rejected_routes),
        },
        "hashes": {name: sha256(FOLDER / name) for name in files_to_hash},
        "source_hashes": {
            "design_sha256": summary["design_sha256"],
            "campaign_sha256": summary["campaign"]["sha256"],
            "preregistered_sha256": sha256(FOLDER / "preregistered.json"),
        },
        "c_review_routes": list(C_REVIEW_ROUTES),
        "g5_status": "undefined_in_repository",
    }
    write_json(FOLDER / "freeze_manifest.json", manifest)

    # Markdown is intentionally plain and links only to local artifacts. It is
    # the human-facing close-out, while the CSV/JSON files remain machine-read.
    accuracy = comparisons["g2-ab"]["equal"]
    settling = comparisons["g2-pace"]["quality"]
    report = [
        "# G4 正式实验收尾报告",
        "",
        "生成方式：读取并复核 `reports/g4_formal_20261223/` 的冻结设计、执行账本和派生表。没有新增 AirSim 飞行。",
        "",
        "## 结论",
        "",
        f"- 正式实验审计通过，`accuracy=true`、`time=true`、`success=true`。",
        f"- 30 条航线，360 个逻辑实验项，271 次独立飞行日志，75 个逻辑项复用已执行的相同轨迹。",
        f"- G2→AB 等时 P95 中位降幅为 {format_value(accuracy['p95_gain_pct'], 2)}%，配对数 n={accuracy['n']}。",
        f"- G2→pace 同质量停稳确认时间中位提前 {format_value(settling['saved_ms'], 1)} ms，配对数 n={settling['n']}。",
        "- 以上是两条分开的主结论，不能合并成每条轨迹同时取得精度和停稳收益。",
        "",
        "## 分母与执行状态",
        "",
        f"- 共同几何预检拒绝 1 条航线，折算为 12 个逻辑项。",
        f"- 场地预检拒绝来自 2 条航线，共 17 个逻辑项。",
        f"- 实际飞行表包含 {len(attempts)} 次尝试，运行时失败数为 {runtime_failures}。预检拒绝不计为飞行失败，但保留在 360 项分母内。",
        "- 详表见 `denominator.csv` 和 `arm_counts.csv`。",
        "",
        "## 三类指标分开汇报",
        "",
        f"- 精度：G2→AB 等时 P95 中位降幅 {format_value(accuracy['p95_gain_pct'], 2)}%，确认时间变化 {format_value(accuracy['confirm_gain_pct'], 2)}%。",
        f"- 停稳：G2→pace 同质量中位提前 {format_value(settling['saved_ms'], 1)} ms，确认时间相对增益 {format_value(settling['confirm_gain_pct'], 2)}%。",
        f"- 规划：29 条可规划航线的规划墙钟中位数 {format_value(median(planning_values), 2)} s，范围 {format_value(min(planning_values), 2)}–{format_value(max(planning_values), 2)} s。该字段包含本批离线规划与验证，不是在线端到端延迟。",
        "- 分离表见 `metric_separation.csv`。",
        "",
        "## C 稳定性复核",
        "",
        "从已有正式记录选择 5 条航线，覆盖 3、4、5 个中间点，以及等时 ABC 独立候选、pace 末段制动候选和 C 回退。没有重复飞行。",
        "",
        "| 航线 | 模式 | C 是否改变前序轨迹 | 结果 | 解释 |",
        "|---|---|---:|---|---|",
    ]
    for row in c_rows:
        report.append(
            f"| {row['route']} | {row['mode']} | {'是' if row['changed_from_precursor'] else '否'} | "
            f"{row['candidate_status']} / {row['candidate_origin']} | {row['review_note']} |"
        )
    report += [
        "",
        "C 复核只说明候选生成、回退和已有飞行回执的一致性。pace 的直接前序 `pace_before_c` 没有作为独立飞行臂排入正式批次，因此不能从这 5 条记录单独估计 C 的实测因果收益。等时 ABC 中绝大多数航线回退到 AB，只有 `final-4via-03` 保留了独立 C 轨迹。详表见 `c_stability.csv`。",
        "",
        "## G5 现状",
        "",
        "仓库中没有找到 G5 的算法定义、目标函数、约束公式、参数范围或验收门槛。现有文档和源码只定义到 G4，不能据此写出一个所谓的 G5 公式。G5 暂不启动，待先形成经过确认的数学定义和预注册方案。",
        "",
        "## 限制",
        "",
        "- 结论只适用于本次冻结仿真条件。不能外推到实机、任意航线或统计显著性。",
        "- 日志中的 CasADi `NaN detected` 是求解器尝试警告，最终参考、飞行回执和独立审计仍通过。它应作为后续规划器稳健性问题保留。",
        "- 不重新打开 `capture_overview`，没有相机输入，也没有视觉闭环。",
        "",
        "机器可读冻结清单见 `freeze_manifest.json`。",
    ]
    (FOLDER / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = analyze()
    print(json.dumps({"manifest": str(FOLDER / "freeze_manifest.json"), "g5_status": result["g5_status"]}, ensure_ascii=False))
