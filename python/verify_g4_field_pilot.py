"""Recompute measured pilot results and export one row per attempt or rejection."""
import argparse
import csv
from pathlib import Path

from run_g4_refined import provenance, read_json
from verify_g4_c import measure


def verify(folder, retries):
    path = folder / "design.json"
    digest = provenance(path)["sha256"]
    design = read_json(path)
    campaign = read_json(folder / "campaign.json")
    if digest != campaign["design_sha256"] or digest != (folder / "design.sha256").read_text("ascii"):
        raise ValueError("Changed pilot design")
    attempts = [(key, row, "campaign.json") for key, row in campaign["results"].items()]
    for path in retries:
        retry = read_json(path)
        if retry["design_sha256"] != digest or retry["key"] not in campaign["results"]:
            raise ValueError("Retry does not match original campaign")
        attempts.append((retry["key"], retry["result"], path.name))
    expected = {f"{name}/{arm}" for name, route in design["routes"].items() for arm in route["references"]}
    if set(campaign["results"]) != expected:
        raise ValueError("Pilot campaign incomplete")
    for key, row, receipt in attempts:
        name, arm = key.split("/")
        ref = design["routes"][name]["references"][arm]
        field = ref["field"]
        if (row["status"] == "field_rejected") != (not field["accepted"]) or row["status"] == "running":
            raise ValueError(f"Unexpected preflight or attempt state for {key}")
        run = Path(row["run"]) if row.get("run") else None
        measured = measure(run, ref, row) if row["status"] == "passed" else {}
        if run is not None:
            run = Path("logs") / run.name
        yield {
            "航线": name, "组别": arm, "回执": receipt, "状态": row["status"],
            "计划时长_s": ref["duration_s"], "预测最小边界余量_m": field["minimum_m"],
            "最紧边界": field["face"], "回退来源": ref["fallback"], "样本数": row.get("samples"),
            "正交误差P95_m": measured.get("p95_m"), "确认停稳_s": measured.get("confirm_s"),
            "最大采样间隔_s": measured.get("max_gap_s"),
            "峰值加速度_mps2": row.get("measured_peak_acceleration_mps2"),
            "条件指纹": measured.get("condition"), "采样CSV_SHA256": measured.get("csv", {}).get("sha256"),
            "原始日志": run, "失败说明": row.get("runtime_error") or row.get("audit", {}).get("error"),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--retry", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(verify(args.folder.resolve(), args.retry))
    with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} ledger rows")
