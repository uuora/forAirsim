"""Render the observed paired changes directly from the verified CSV."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def draw(folder):
    with (folder / "comparison/pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    routes = sorted({row["route"] for row in data})
    blue, green, ink = "#275a9c", "#08786b", "#172941"
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                         "xtick.color": "#526477", "ytick.color": ink})
    fig, panels = plt.subplots(1, 2, figsize=(11.5, 6.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.12, bottom=.15, right=.965, top=.78, wspace=.18)
    fig.text(.03, .92, "加上自适应制动后，哪条航线更早停稳？", weight="bold", fontsize=18)
    fig.text(.03, .855, f"SmallField   /   {len(routes)} 条开发航线   /   {len(data)} 对实测   /   同一路径的 B 与 B+C",
             fontsize=10, color="#53677a")
    for panel, color, title in zip(panels, (green, blue), ("提前停稳时间（毫秒）", "路径偏差 P95 减少量（毫米）")):
        panel.set_axisbelow(True)
        panel.set_title(title, fontsize=12, loc="left", pad=12)
        panel.grid(axis="x", linewidth=.6, color="#dfe6ef")
        panel.axvline(0., color="#77818e", lw=1.)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=6))
        for i, route in enumerate(routes):
            part = [row for row in data if row["route"] == route]
            if panel is panels[0]:
                values = [-1000 * float(r["measured_delta_s"]) for r in part]
            else:
                values = [1000 * (float(r["b_p95_m"]) - float(r["other_p95_m"])) for r in part]
            mid = median(values)
            if i % 2 == 0:
                panel.axhspan(i-.5, i+.5, color="#f4f7fa", zorder=-3)
            panel.plot([0., mid], [i, i], color=color, lw=3, alpha=.32)
            for j, (xval, row) in enumerate(zip(values, part)):
                offset = (j - (len(part)-1) / 2.) * .16
                dot = color if row["same_quality"] == "True" else "#b74724"
                panel.scatter(xval, i+offset, color="white", edgecolor=dot, linewidth=1.2, s=27, zorder=3)
            panel.scatter(mid, i, marker="D", color=color, s=22, zorder=4)
        panel.margins(x=.12)
    panels[0].set_yticks(range(len(routes)), [r.removeprefix("random-") for r in routes])
    panels[0].set_ylim(len(routes)-.5, -.5)
    legend = [Line2D([], [], marker="o", markerfacecolor="white", color=ink, ls="", label="每轮配对"),
              Line2D([], [], marker="D", color=ink, ls="", label="航线中位数")]
    if any(r["same_quality"] != "True" for r in data):
        legend.append(Line2D([], [], marker="o", markerfacecolor="white", color="#b74724",
                             ls="", label="超出同质量条件"))
    fig.legend(handles=legend, frameon=False, ncol=len(legend), loc="lower left", bbox_to_anchor=(.02, .008))
    fig.text(.965, .045, "正值表示改善，负值表示退步。时间按仿真时间戳计算。", fontsize=9,
             color="#53677a", ha="right")
    fig.savefig(folder / "航线对比.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent)
