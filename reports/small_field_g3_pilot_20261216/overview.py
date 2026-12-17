"""Build the index and the cross-route comparison from the independently audited pages."""
import csv
from html import escape
from pathlib import Path

from pilot import GROUPS, HERE, ROUTE, read
from publish import COLORS, LABELS, fmt, table

OUT = HERE.parents[1] / "outputs" / HERE.name
ROUTES = {ROUTE: "大转弯", "random-3via-07": "较缓转弯", "random-3via-02": "短末段"}


def main():
    summaries = []
    for route, category in ROUTES.items():
        result = read(OUT / route / "data/results.json")
        for row, bend_rmse in zip(result["summary"], result["combined_turns_m"], strict=True):
            summaries.append(dict(route=route, category=category, **row, turn_rmse_m=bend_rmse))
    with (OUT / "跨航线汇总.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    parts = []
    for route, category in ROUTES.items():
        comparisons = [row for row in summaries if row["route"] == route]
        uniform, local = comparisons[1:]
        delta = local["turn_rmse_m"] - uniform["turn_rmse_m"] if None not in (
            local["turn_rmse_m"], uniform["turn_rmse_m"]) else None
        heading = f'<h2><a href="{route}/index.html">{escape(route)} · {category}</a></h2>'
        note = (f'等时长对照的弯道横向 RMSE 变化 {delta*100:+.2f} cm。'
                if delta is not None and local["outcome"] == uniform["outcome"] == "通过"
                else '请查看该航线的覆盖状态与验收回执。')
        metrics = table(
            ("组别", "验收", "参考 (s)", "跟踪 (s)", "弯道横向 RMSE (cm)", "终点误差 (cm)"),
            [(LABELS[row["group"]], row["outcome"], fmt(row["reference_s"]), fmt(row["tracking_s"]),
              fmt(row["turn_rmse_m"], 2, 100), fmt(row["terminal_error_m"], 2, 100)) for row in comparisons])
        parts.append(f'<section>{heading}<p>{note}</p>{metrics}</section>')

    passing = sum(result["outcome"] == "通过" for result in summaries)
    markup = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SmallField · G3 三条航线</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f7f6;color:#152b35;font:15px/1.55 "Microsoft YaHei UI",system-ui,sans-serif}
header{background:#153c40;color:#fff;padding:30px max(22px,calc((100vw - 1080px)/2))}
header h1{margin:0;font-size:clamp(24px,4vw,34px)}header p{margin:6px 0;color:#e0eeeb}
main{max-width:1124px;margin:auto;padding:22px;display:grid;gap:14px}
section{background:#fff;border:1px solid #d5e2e3;border-radius:10px;padding:18px}h2{font-size:19px;margin:0}section p{margin:5px 0 12px;color:#4d6368}
a{color:#086c63}header a{color:#d5f6ee}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #e0e8e8}th{background:#edf5f4}
th:first-child,td:first-child{text-align:left}tbody tr:last-child td{border-bottom:0}
</style>
<header><h1>SmallField · G3 局部调速对照</h1>
<p>三维 C² 五次 PH · 三条航线 · @@PASS@@ 项通过独立审计</p>
<p><a href="跨航线汇总.csv">下载跨航线汇总 CSV</a></p></header>
<main>@@CASES@@
<section><h2>数据来源</h2><p>各航线页面含三维回放、速度和加速度曲线、航点验收、逐帧遥测及冻结参考。每条路线每组一次。G2 复用存档求解，跟踪按 AirSim 时间统计。</p></section>
</main></html>
"""
    (OUT / "index.html").write_text(markup.replace("@@CASES@@", "".join(parts)).replace(
        "@@PASS@@", f"{passing}/{len(summaries)}"), encoding="utf-8")


if __name__ == "__main__":
    main()
