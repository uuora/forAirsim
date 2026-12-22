"""Readable route-balanced G4 comparison tables from the portable evidence."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from check_g4_tables import check_table, key_of, read, read_rows
from check_g4_samples import verify_export as check_samples
from g4_settling_sensitivity import verify_export as check_events


def fmt(value, decimals=2, unit="", sign=False):
    if value is None:
        return "—"
    n = round(value, decimals)
    return ("+" if sign and n>0 else "") + f"{n or 0:.{decimals}f}" + unit


def balanced(items, field):
    by_route = defaultdict(list)
    for row in items:
        if row.get(field) not in (None, ""):
            by_route[row["route"]].append(float(row[field]))
    return median(median(v) for v in by_route.values()) if by_route else None


def table(headers, entries):
    width = len(headers)
    content = ["| "+" | ".join(headers)+" |", "|:---|"+"---:|"*(width-1)]
    for row in entries:
        if len(row)!=width:
            raise ValueError("Missing table cells")
        content.append("| "+" | ".join(str(x) for x in row)+" |")
    return "\n".join(content)


def contrast_name(label):
    return " → ".join(part.upper() if part in ("g0","g2") else part for part in label.split("_vs_"))


def forecast_comparison(rows, summary, arms):
    forecasts = defaultdict(list)
    for row in rows:
        if row["arm"] not in arms or row["status"]!="passed":
            continue
        task = summary["routes"][row["route"]]
        ref = task["references"][row["arm"]]
        for model, label in (("translational_prediction", "平移模型"), ("predicted", "姿态模型")):
            pred = ref[model]
            x = float(row["p95_m"])
            dt = pred["confirm_s"]-float(row["confirm_s"]) if pred["confirm_s"] is not None else None
            forecasts[label].append(dict(route=row["route"], error_mm=abs(x-pred["p95_m"])*1000.,
                                         error_ms=abs(dt)*1000. if dt is not None else None,
                                         false_pass=pred["p95_m"]<=.2<x, false_fail=x<=.2<pred["p95_m"]))
    result = []
    for label, runs in forecasts.items():
        result.append([label, len(runs), fmt(balanced(runs,"error_mm")), fmt(balanced(runs,"error_ms")),
                       sum(r["false_pass"] for r in runs), sum(r["false_fail"] for r in runs),
                       sum(r["error_ms"] is None for r in runs)])
    return table(["预测器", "执行数", "P95 绝对误差 mm", "确认绝对误差 ms", "误判达标", "误判超限",
                  "无确认预测"], result)


def supplementary(folder, receipt, summary, runs, primary):
    pairs = read_rows(folder/"pairs.csv")
    data = check_samples(folder,receipt,runs,read_rows(folder/"timing.csv"))
    events = check_events(folder,summary,runs,pairs)
    results,other = [],[]
    nominal = []
    for key in primary:
        base,arm = key.split("_vs_")
        # Use the same main population for every diagnostic within a contrast.
        group = "same_quality" if arm in ("guarded","rapid") else "all"
        eligible = summary["contrasts"][key][group]["per_route"]
        selected = [p for p in pairs if (p["base"],p["arm"])==(base,arm) and p["route"] in eligible]
        values = []
        for p in selected:
            x,y = data[key_of(dict(p,arm=base))],data[key_of(p)]
            deltas = {field:y[field]-x[field] for field in x}
            percentages = {field+"_pct":100*(1.-y[field]/x[field]) for field in
                           ("lateral_above_010_m","lateral_above_030_m")}
            values.append(dict(route=p["route"],**deltas,**percentages,
                               **{field:float(p[field]) for field in
                                  ("rmse_delta_m","peak_delta_m","max_waypoint_delta_m","p95_reduction_pct")}))
        def change(k,factor=100.):
            return fmt(factor*balanced(values,k),sign=True) if values else "—"
        name = contrast_name(key)
        results.append([name,len(values),change("coverage"),change("lateral_above_010_m_pct",1.),
                        change("p95_reduction_pct",1.),change("lateral_above_030_m_pct",1.),
                        change("absolute_tangent_p95_m"),change("position_p95_m"),change("rmse_delta_m")])
        other.append([name,change("peak_delta_m"),change("max_waypoint_delta_m"),
                      change("velocity_error_p95_mps"),change("low_position_p95_m"),
                      change("low_measured_speed_p95_mps")])
        for row in events:
            if (row["base"],row["arm"],row["subset"]) != (base,arm,group):
                continue
            result = [name,f'{row["radius_m"]:.2f} / {row["speed_mps"]:.2f} / {row["hold_s"]:.1f}',
                      f'{row["paired_confirmations"]}/{row["original_pairs"]}',
                      f'{row["reexit_base"]}/{row["reexit_candidate"]}']
            result.extend(fmt(row[k],1,sign=True) for k in ("earlier_ms","earlier_10cm_ms",
                          "remaining_after_10cm_saved_ms","remaining_after_last_waypoint_saved_ms"))
            nominal.append(result)
    return ["### 逐帧复算和补充检查",
            "以下是补充诊断。快速组和质量约束组仅使用各轮均满足同质量的航线，等时精度使用共同确认的配对。"
            "移动帧覆盖率变化以百分点计。三种参考速度下的横向 P95 降幅以百分比计，正值表示改善。"
            "其余各列均为候选减对照，正值表示误差或速度增大。切向误差取绝对值，"
            "全程指从跟踪开始到参考结束后首个验收帧，不含额外观察。",
            table(["对照 → 候选","配对","覆盖率变化","横向 >0.10","横向 >0.20","横向 >0.30",
                   "切向 P95 cm","全程位置 P95 cm","RMSE cm"],results),
            "低速段包括参考速度 ≤ 0.20 m/s 的帧。航点偏差取各中间点到实测采样点的最近距离，再取各航点最大值。"
            "速度误差是实测与参考速度向量之差的模长，低速段实测速率单列。",
            table(["对照 → 候选","位置峰值 cm","航点偏差 cm","速度误差 P95 cm/s","低速位置 P95 cm",
                   "低速实测速率 P95 cm/s"],other),
            "以下逐对重算停稳。每组第一行为原判据，其余三行改变单次检查的门槛或维持时间，"
            "沿用原有配对，不改验收。后两列分别在每次飞行离开起点 10 cm、按序通过最后中间点后重新计时。"
            "正值表示候选用时较短。缺少确认的样本不补值，再越界按对照和候选分别计数。",
            table(["对照 → 候选","距离 m / 速率 m/s / 维持 s","确认对 / 原对","再越界",
                   "提前 ms","起步提前 ms","起步后节省 ms","最后中间点后节省 ms"],nominal),
            " · ".join(f"[{title}]({folder.name}/{path})" for title,path in (
                ("逐帧复算回执","sample_audit.json"),("误差分量","tracking_diagnostics.csv"),
                ("停稳事件","settling_events.csv"),("停稳补充检查","settling_sensitivity.csv")))]


def section(folder, supplements=False):
    receipt = check_table(folder)
    s = read(folder/"summary.json")
    rows = read_rows(folder/"runs.csv")
    detail = read(folder/"sensitivity.json")
    p = s["protocol"]
    attitude = "guarded" in p["arms"]
    primary = ["_vs_".join(x) for x in p["method"]["primary"]]
    name = {"development":"开发验证", "pilot":"试飞", "holdout":"新航线验证"}[p["stage"]]
    header = "## "+name+(" · 姿态模型十组" if attitude else " · 平移模型七组")
    rejected = s["outcomes"].get("planning_rejected",0)
    passed = s["outcomes"].get("passed",0)
    missing = s["outcomes"].get("unconfirmed",0)
    started = s.get("reference_started",s["flights"])
    out = [header, f"共 {len(s['routes'])} 条航线，各 {p['rounds']} 轮，计划 {s['requested']} 项，"
           f"预检拒绝 {rejected} 项。生成 {s['flights']} 条执行记录，{started} 项进入跟踪。"
           f"在全部执行记录中，{passed} 项通过并确认，"
           f"{s['flights']-passed-missing} 项未通过，{missing} 项未确认。确认后再次越界 {s['reexits']} 次。"]
    if not rows:
        return out
    timing = s["timing"]
    gap = timing["gap_ms"]
    stages = timing["by_stage"]
    out.append(f"{started} 项跟踪记录的首帧间隔中位数 {fmt(gap['median'],1)} ms，P95 为 {fmt(gap['p95'],1)} ms，"
               f"最大 {fmt(gap['maximum'],1)} ms。启动切换、跟踪、终点观察分别超时 "
               f"{stages.get('handoff',0)}、{stages.get('tracking',0)}、{stages.get('observation',0)} 次。"
               f"另有 {len(timing['preflight_retries'])} 次起飞前重启。"
               f"批次从调度开始到结束共 {fmt(s['batch']['elapsed_wall_s']/60.,1)} 分钟。")
    if s.get("dispatch_interruption"):
        info = s["dispatch_interruption"]
        out.append(f"调度 {info['key']} 时中断，仅有启动标记，没有对应飞行日志，无法核实原尝试是否起飞或落地。"
                   f"保留全部 {info['preserved']} 条已结束的记录，按原计划从这一项开始完成其余 {info['rest']} 项。"
                   f"含中断在内共有 {info['dispatches_including_interruption']} 次调度尝试。"
                   f"总墙钟包含中断至恢复的 {fmt(info['interval_s']/3600.,2)} 小时。"
                   f"[中断与续跑清单]({folder.name}/interruption.json)")
    if s.get("boundary_events"):
        events = s["boundary_events"]
        out.append(f"另有 {len(events)} 次跟踪中机体参考点超出场地，触发保护，均计失败。"
                   "这是首次检测越界的状态，保护触发后没有继续执行，无法由这些值推算继续飞行时的最大越界量。"
                   "场地越界与确认停稳后再离开终点容差区分别计数。")
        evidence = []
        for key,event in events.items():
            face = event["guard"]["face"]
            axis = "xyz".index(face[0])
            link = f"[{key}]({folder.name}/boundary/{key.replace('/','_')}.json)"
            evidence.append([link,face,fmt((event["fault"]["sim_timestamp_ns"]-event["first_stamp_ns"])*1e-9,3),
                             fmt(event["previous_position"][axis],5),fmt(event["reference_at_fault"][axis],5),
                             fmt(event["fault"]["position_zup_m"][axis],5),fmt(-1000.*event["guard"]["minimum_m"],3)])
        out.append(table(["轮次 / 航线 / 组","边界","时间 s","上一帧实测 m","同步参考 m","触发帧实测 m",
                          "触发帧越界 mm"],evidence))
    sleep = s.get("host_interruption")
    if sleep:
        out.append(f"批次总耗时含主机空闲睡眠 {fmt(sleep['elapsed_sleep_s']/60,1)} 分钟。"
                   f"`{sleep['event']['key']}` 终点观察只采到 {fmt(sleep['observed_s'],3)} s，"
                   f"状态为 {sleep['outcome']}，按失败保留。该次最长主机采样间隔为 "
                   f"{fmt(sleep['host_gap_s'],1)} s，对应仿真间隔 {fmt(sleep['sim_gap_s']*1000,1)} ms。")
    if s.get("recovery"):
        info = s["recovery"]
        stop = info["stop"]
        out.append(f"第 {stop['records_before']} 项 {stop['key']} 起飞超时，未开始参考跟踪，"
                   f"不计入首帧间隔和性能配对。原始落地与运行时关闭标记均为假，解除解锁未获确认。"
                   f"独立读取的 {stop['ground_samples']} 次状态均在地面且旋翼静止、控制权已释放，随后关闭仿真。"
                   f"保留该失败，后续仅运行余下 {stop['records_after']} 项。批次总耗时包含停机和恢复间隔 "
                   f"{fmt(info['recovery_interval_s']/60.,1)} 分钟。"
                   f"[原始记录索引与续跑清单]({folder.name}/recovery/continuation.json) · "
                   f"[地面状态与解除解锁回执]({folder.name}/recovery/independent_release.json)")
    costs = [row["planning_wall_s"] for row in s["routes"].values()]
    parent = [row["parent_planning_wall_s"] for row in s["routes"].values() if row["parent_planning_wall_s"]]
    out.append(f"全部方法和候选的离线规划每条航线中位数 {fmt(median(costs))} s，合计 {fmt(sum(costs))} s。"
               + (f"另有前一阶段生成全部父参考的开销，中位数 {fmt(median(parent))} s，"
                  f"合计 {fmt(sum(parent))} s。" if parent else "")
               + ("本批重新生成 PH 和 G2。" if p["stage"]=="holdout" else "开发航线复用既有 PH 和 G2。"))
    out.append("### 逐方法表现")
    arms = []
    for arm in p["arms"]:
        runs = [r for r in rows if r["arm"]==arm]
        ok = [r for r in runs if r["status"]=="passed"]
        fallback = sum(bool(r["fallback"]) for r in runs)
        measured = lambda k,f=1.,n=3: fmt(balanced(ok,k)*f,n) if ok else "—"
        arms.append([arm, f"{len(ok)}/{len(runs)}", fallback, sum(float(r["p95_m"])>.20 for r in ok),
                     measured("reference_s"), measured("confirm_s"), measured("p95_m",100.,2),
                     measured("rmse_m",100.,2), measured("command_to_confirm_wall_s"),
                     fmt(balanced(runs,"increment_s"))])
    out.append(table(["组别","确认 / 记录","回退","P95 超限","参考 s","确认 s","P95 cm","位置 RMSE cm",
                      "指令至确认 s","规划增量 s"],arms))
    out.append("### 配对结果")
    effects = []
    for key,stats in s["contrasts"].items():
        common = stats["all"]
        full = stats["complete"]
        strict = stats["same_quality"]
        value = lambda group,k,n=2: fmt(group["medians"].get(k),n,sign=True)
        effects.append([("**"+contrast_name(key)+"**" if key in primary else contrast_name(key)),
                        common["pairs"],common["routes"],full["routes"], common["fallbacks"],
                        value(common,"duration_delta_s",3), value(common,"p95_reduction_pct"),
                        value(common,"earlier_ms",1), value(common,"earlier_pct"),
                        common["same_quality_pairs"],strict["routes"], value(strict,"earlier_pct")])
    out.append(table(["对照 → 候选","配对","航线","齐全","回退","参考差 s","P95 降幅 %","提前 ms","提前 %",
                      "同质量对","严格航线","严格提前 %"],effects))
    out.append("### 主要比较的完整性和稳定性")
    diagnostics = []
    for key in primary:
        stats = s["contrasts"][key]
        common = stats["all"]
        info = detail[key]
        loss = info["accounting"]
        diagnostics.append(f"**{contrast_name(key)}** 共计划 {loss['planned_pairs']} 对，预检拒绝 "
                           f"{loss['rejected_pairs']} 对，缺少共同确认 {loss['unmatched_pairs']} 对。"
                           f"共同确认中 {loss['same_reference_pairs']} 对使用相同参考。"
                           f"对照和候选 P95 分别超限 {loss['base_over_20cm']}、{loss['candidate_over_20cm']} 对，"
                           f"其中仅因对照超限而不合格 {loss['only_base_over_20cm']} 对。"
                           f"相对上限未通过 {loss['ratio_over_105pct']} 对，两组分别再越界 "
                           f"{loss['base_reexit']}、{loss['candidate_reexit']} 对。各原因可重叠。")
        entries = []
        for subset, title in (("all","共同确认"),("complete","全部轮次"),("same_quality","严格同质量")):
            group = stats[subset]
            metrics = group["medians"]
            observed = info[subset]
            def span(field):
                q = observed[field]
                if q and q["omit_one_min"] is not None:
                    return fmt(q["omit_one_min"])+" 至 "+fmt(q["omit_one_max"])
                return "—"
            entries.append([title, group["routes"], group["pairs"],
                            fmt(metrics.get("p95_reduction_pct")),span("p95_reduction_pct"),
                            fmt(metrics.get("time_p95_reduction_pct")),fmt(metrics.get("arc_p95_reduction_pct")),
                            fmt(metrics.get("earlier_pct")),span("earlier_pct")])
        diagnostics.append(table(["范围","航线","对数","P95 降幅 %","去一条航线 %","时间加权 %","弧长加权 %",
                                  "确认提前 %","去一条航线 %"],entries))
        if common["pairs"]:
            m = common["medians"]
            diagnostics.append(f"共同确认中 {common['p95_at_least_15pct']} 对 P95 降幅至少 15%，"
                               f"{common['at_least_3pct_and_same_quality']} 对符合单对质量条件且确认至少提前 3%。"
                               f"离开起点 10 cm 的时间变化 {fmt(-m['earlier_10cm_ms'],1,sign=True)} ms，"
                               f"指令至确认耗时变化 {fmt(m['command_delta_s'],3,sign=True)} s，"
                               f"离线规划增量差 {fmt(m['extra_planning_budget_s'],2,sign=True)} s。")
    out.extend(diagnostics)
    if attitude:
        out.extend(["### 同一参考上的模型误差",
                    "用 G0、G2、快速、均匀、弯道、平移六组的实际执行核对两套预测。"
                    "剔除由姿态模型选解的四组，仍有部分参考经过平移模型筛选。"
                    "误判只计算单次 P95 是否超过 20 cm，未确认的预测不赋予时间误差。",
                    forecast_comparison(rows,s,{"g0","g2","rapid","uniform","curvature","precision"})])
    if supplements:
        out.extend(supplementary(folder,receipt,s,rows,primary))
    out.append(" · ".join(f"[{title}]({folder.name}/{path})" for title,path in (
        ("逐次数据","runs.csv"),("全部配对","pairs.csv"),("逐航线结果","route_effects.csv"),
        ("时序与失败","timing.csv"),("启动与落地","attempts.csv"),("冻结参数与统计","summary.json"))))
    return out


def generate(folders, supplements=False):
    sections = ["# G4 调速对照明细",
                "各批次单独计算。表中先对同航线重复取中位数，再对航线取中位数。"
                "逐方法的性能列只统计该方法通过并确认的记录，回退和规划增量按全部执行记录计算。"
                "因分母和运算次序不同，两个逐方法中位数相减可能与配对结果不同。",
                "加粗行是主要比较。参考差、离开起点 10 cm 的时间变化、指令至确认的耗时变化和规划增量差均为候选减对照。"
                "误差降幅与确认提前则为对照减候选，百分比采用各自的对照值作分母，正值表示改善。"
                "P95 使用参考速度超过 0.20 m/s 的帧，位置 RMSE 使用跟踪开始至终点验收的全部帧。",
                "齐全要求每轮都通过并确认。严格航线还要求每轮的两组 P95 均不超过 20 cm，候选不超过对照的 105%，"
                "两组均无确认后再次越界。单对质量和整条航线是否齐全分开统计。回退按候选标记计数。"
                "去一条航线的范围是逐条去掉一条航线后重算中位数所得的最小值至最大值，仅检查结果敏感性。",
                "参考时长与确认时刻使用仿真时间。指令至确认使用主机时钟，包含起飞准备。"
                "规划增量根据离线批量执行中记录的相关阶段累加，G0 和 G2 为零基点，未计入原路径和 G2 生成、"
                "最终复核、磁盘写入等公共开销。规划与飞行分开运行，无法据此推算首次请求总耗时。"]
    for folder in folders:
        sections.extend(section(folder,supplements))
    return "\n\n".join(sections)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--supplements", action="store_true", help="Check and include per-sample diagnostics")
    args = parser.parse_args()
    args.out.write_text(generate(args.folders,args.supplements), encoding="utf-8")
