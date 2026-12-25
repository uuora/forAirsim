"""Build a self-contained HTML dashboard for the frozen G4 formal results."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "reports" / "g4_formal_20261223"
OUTPUT = DATA_DIR / "index.html"


def read_json(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def read_csv(name):
    with (DATA_DIR / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _median(rows, field, scale=1.0):
    values = [float(row[field]) * scale for row in rows if row.get(field, '') not in ('', None)]
    return round(statistics.median(values), 6) if values else None


def build_primary_comparison(metrics):
    """Build the three-method table from passed formal rows only.

    G4-AB is the primary improved arm for the equal-time accuracy comparison.
    G4-ABC is kept as a companion value because most of its records fall back to AB.
    Planning wall time is route-level batch timing, so it is explicitly marked as such.
    """
    specs = [
        ('g0', '基线 G0 · 普通计时'),
        ('g2', '原始 TOPPQuad G2'),
        ('ab', 'G4-AB 正式改进臂'),
    ]
    result = []
    for arm, label in specs:
        passed = [row for row in metrics if row.get('arm') == arm and row.get('status') == 'passed']
        route_planning = {}
        for row in passed:
            value = row.get('planning_wall_s', '')
            if value not in ('', None):
                route_planning[row.get('route', '')] = float(value)
        result.append({
            'arm': arm,
            'label': label,
            'n': len(passed),
            'pass_rate': len(passed) / 30.0,
            'planning_wall_s': round(statistics.median(route_planning.values()), 6) if route_planning else None,
            'confirm_s': _median(passed, 'confirm_s'),
            'rmse_cm': _median(passed, 'rmse_m', 100.0),
            'p95_cm': _median(passed, 'p95_m', 100.0),
            'full_abc_rmse_cm': None,
        })
    abc = [row for row in metrics if row.get('arm') == 'abc' and row.get('status') == 'passed']
    abc_rmse = _median(abc, 'rmse_m', 100.0)
    for row in result:
        if row['arm'] == 'ab':
            row['full_abc_rmse_cm'] = abc_rmse
    return result


def main():
    metrics = read_csv("metrics.csv")
    payload = {
        "summary": read_json("summary.json"),
        "manifest": read_json("freeze_manifest.json"),
        "denominator": read_csv("denominator.csv"),
        "arms": read_csv("arm_counts.csv"),
        "separation": read_csv("metric_separation.csv"),
        "c_stability": read_csv("c_stability.csv"),
        "metrics": metrics,
        "primary_comparison": build_primary_comparison(metrics),
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.replace("__G4_DATA__", data)
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TOPPQuad · G4 正式实验数据台</title>
<style>
:root {
  --ink: #16242a;
  --muted: #5f7379;
  --line: #d7e1e4;
  --paper: #ffffff;
  --canvas: #edf2f3;
  --navy: #102e3a;
  --teal: #087f73;
  --teal-soft: #e4f4f0;
  --blue: #275da9;
  --amber: #b5631e;
  --red: #b6383b;
  --shadow: 0 12px 35px rgba(22, 36, 42, .09);
}
* { box-sizing: border-box; }
html, body { overflow-x: hidden; }
body {
  margin: 0;
  color: var(--ink);
  background: var(--canvas);
  font: 15px/1.55 "Segoe UI", "Microsoft YaHei", sans-serif;
  font-variant-numeric: tabular-nums;
}
button, select { font: inherit; }
button { cursor: pointer; }
.shell { max-width: 1380px; margin: 0 auto; padding: 26px 24px 64px; }
.hero {
  color: #f7fbfb;
  background: var(--navy);
  border-radius: 10px;
  padding: 28px 30px 25px;
  box-shadow: var(--shadow);
}
.hero-row { display: flex; align-items: flex-start; justify-content: space-between; gap: 24px; }
.eyebrow { color: #83d3c6; font-size: 12px; letter-spacing: .18em; font-weight: 700; }
h1 { margin: 8px 0 7px; font-size: clamp(26px, 3.4vw, 42px); line-height: 1.14; letter-spacing: .01em; }
.hero p { margin: 0; color: #c6d5d8; max-width: 720px; }
.hero p, .meta span { overflow-wrap: anywhere; }
.status { border: 1px solid #65c8b9; color: #d8fff7; background: rgba(8,127,115,.22); padding: 8px 12px; border-radius: 5px; white-space: nowrap; font-weight: 600; }
.meta { display: flex; gap: 20px; flex-wrap: wrap; margin-top: 20px; color: #b5c8cc; font-size: 13px; }
.meta { row-gap: 8px; }
.tabs { display: flex; gap: 7px; flex-wrap: wrap; margin: 18px 0; }
.tab { border: 1px solid var(--line); background: #f7fafb; color: var(--muted); border-radius: 5px; padding: 9px 14px; }
.tab:hover, .tab:focus { border-color: var(--teal); color: var(--teal); outline: 2px solid rgba(8,127,115,.16); }
.tab[aria-selected="true"] { background: var(--teal); border-color: var(--teal); color: white; }
.view { display: none; }
.view.active { display: block; }
.kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.card, .panel { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 2px 10px rgba(22,36,42,.035); }
.card { padding: 16px 17px; min-height: 122px; }
.card-label, .small { color: var(--muted); font-size: 12px; }
.card-value { margin: 7px 0 3px; font-size: clamp(24px, 2.6vw, 34px); font-weight: 700; line-height: 1.05; }
.good { color: var(--teal); }
.warn { color: var(--amber); }
.bad { color: var(--red); }
.panel { padding: 20px; margin-top: 14px; }
.panel-head { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }
h2 { margin: 0; font-size: 18px; }
h3 { margin: 0 0 8px; font-size: 15px; }
.subtle { color: var(--muted); font-size: 13px; }
.three-col { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.metric-band { border: 1px solid var(--line); border-radius: 7px; padding: 14px; }
.metric-band .value { font-size: 26px; font-weight: 700; margin: 3px 0; }
.bar { height: 9px; background: #e9eff0; border-radius: 3px; overflow: hidden; margin: 10px 0 5px; }
.bar > i { display: block; height: 100%; background: var(--teal); border-radius: inherit; }
.bar.blue > i { background: var(--blue); }
.bar.amber > i { background: var(--amber); }
.ledger { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.ledger-item { padding: 12px; background: #f6f9f9; border-left: 3px solid var(--line); }
.ledger-item strong { display: block; font-size: 22px; }
.note { background: #f6f9f9; border-left: 3px solid var(--teal); padding: 12px 14px; color: #40565d; }
.table-wrap { overflow-x: auto; margin-top: 11px; }
table { border-collapse: collapse; width: 100%; min-width: 720px; }
th, td { padding: 9px 10px; border-bottom: 1px solid #e5ecee; text-align: right; white-space: nowrap; }
th { background: #f5f8f8; color: var(--muted); font-size: 12px; font-weight: 600; }
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: #f5fbfa; }
.pill { display: inline-flex; align-items: center; border-radius: 4px; padding: 3px 8px; font-size: 12px; font-weight: 600; background: var(--teal-soft); color: var(--teal); }
.pill.warn { background: #fff0df; color: var(--amber); }
.pill.bad { background: #fde8e8; color: var(--red); }
.controls { display: flex; gap: 12px; align-items: end; flex-wrap: wrap; margin-top: 13px; }
label { color: var(--muted); font-size: 13px; }
select { display: block; min-width: 180px; margin-top: 4px; border: 1px solid #b9c9cd; border-radius: 5px; background: white; padding: 8px 10px; color: var(--ink); }
.route-grid { display: grid; grid-template-columns: 255px 1fr; gap: 14px; margin-top: 14px; }
.route-list { max-height: 570px; overflow: auto; border: 1px solid var(--line); border-radius: 7px; background: #f8fbfb; }
.route-list button { width: 100%; text-align: left; border: 0; border-bottom: 1px solid var(--line); background: transparent; padding: 10px 12px; color: var(--ink); }
.route-list button:hover, .route-list button.active { background: var(--teal-soft); color: var(--teal); }
.route-list button strong { display: block; font-size: 14px; }
.route-list button span { color: var(--muted); font-size: 12px; }
.route-detail { min-width: 0; }
.detail-title { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.detail-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 10px; margin-top: 12px; }
.detail-box { background: #f6f9f9; padding: 11px 12px; border-left: 3px solid var(--line); }
.detail-box strong { display: block; font-size: 18px; margin-top: 3px; }
.comparison-table th, .comparison-table td { min-width: 150px; }
.comparison-table th:first-child, .comparison-table td:first-child { min-width: 230px; }
.method-head { display: block; font-weight: 700; color: var(--ink); }
.method-sub { display: block; margin-top: 2px; color: var(--muted); font-size: 11px; font-weight: 400; }
.delta-note { color: var(--muted); font-size: 12px; margin-top: 10px; }
.footer { color: var(--muted); font-size: 12px; margin-top: 18px; }
@media (max-width: 1050px) { .kpis { grid-template-columns: repeat(3, minmax(0,1fr)); } }
@media (max-width: 760px) {
  .shell { padding: 14px 12px 40px; }
  .hero { padding: 22px 18px; }
  .hero-row { display: block; }
  .status { display: inline-block; margin-top: 16px; }
  .kpis, .three-col, .ledger, .detail-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .route-grid { grid-template-columns: 1fr; }
  .route-list { max-height: 220px; }
}
@media (max-width: 430px) {
  .kpis, .three-col, .ledger, .detail-grid { grid-template-columns: 1fr; }
  .tabs { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tab { min-width: 0; width: 100%; padding: 9px 8px; }
  select { width: 100%; min-width: 0; }
}
</style>
</head>
<body>
<main class="shell">
  <header class="hero">
    <div class="hero-row">
      <div>
        <div class="eyebrow">TOPPQUAD / AIRSIM / G4 FORMAL</div>
        <h1>正式实验数据台</h1>
        <p>冻结条件下的 30 条航线、12 个控制臂和独立审计结果。精度、停稳和规划耗时分开呈现。</p>
      </div>
      <div class="status">● 审计通过</div>
    </div>
    <div class="meta"><span>实验批次 2026-12-23</span><span>无相机输入</span><span>无视觉闭环</span><span>未重复正式批次</span></div>
  </header>

  <nav class="tabs" role="tablist" aria-label="实验数据视图">
    <button class="tab" role="tab" aria-selected="true" data-view="overview">总览</button>
    <button class="tab" role="tab" aria-selected="false" data-view="comparison">G4 正式对比</button>
    <button class="tab" role="tab" aria-selected="false" data-view="accounting">分母与方法</button>
    <button class="tab" role="tab" aria-selected="false" data-view="metrics">三类指标</button>
    <button class="tab" role="tab" aria-selected="false" data-view="c-review">C 复核</button>
    <button class="tab" role="tab" aria-selected="false" data-view="routes">逐航线</button>
  </nav>

  <section id="overview" class="view active" role="tabpanel">
    <div class="kpis" id="kpis"></div>
    <div class="panel">
      <div class="panel-head"><h2>三类结果</h2><span class="subtle">主结论按预登记比较范围计算</span></div>
      <div class="three-col" id="resultBands" style="margin-top:13px"></div>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>实验账本</h2><span class="subtle">拒绝和复用均保留在正式分母中</span></div>
      <div class="ledger" id="ledger" style="margin-top:12px"></div>
    </div>
    <div class="panel"><div class="note">这是当前仿真条件下的 G4 结果。AB 的精度收益和 pace 的停稳收益来自不同主比较，不能合成成一条轨迹同时获得两项收益。C 的 `pace_before_c` 没有作为独立飞行臂，因此 C 只做候选、回退和回执稳定性复核。</div></div>
  </section>

  <section id="comparison" class="view" role="tabpanel">
    <div class="panel">
      <div class="panel-head"><h2>当前 G4 正式主比较</h2><span class="subtle">三维 C² 五次 PH 路径，同一批次的完整三元组</span></div>
      <div class="table-wrap"><table id="primaryComparisonTable" class="comparison-table"></table></div>
      <div class="note" style="margin-top:14px">这一张表才是当前 G4 正式批次的同条件比较。G0、G2、G4-AB 均接在三维 C² 五次 PH 路径上，不能替代其他曲线方法的独立 G4 实测。规划墙钟是航线级批次字段，不是单臂规划速度。</div>
      <div class="delta-note">完整 G4-ABC 的通过项 RMSE 中位数为 <strong id="abcRmseNote"></strong>，其多数记录回退到 AB，C 的独立复核见“C 复核”页。</div>
    </div>
  </section>

  <section id="accounting" class="view" role="tabpanel">
    <div class="panel"><div class="panel-head"><h2>正式分母</h2><span class="subtle">30 条航线 × 12 个方法 = 360 个逻辑项</span></div><div id="accountingChart" style="margin-top:14px"></div><div class="table-wrap"><table id="denominatorTable"></table></div></div>
    <div class="panel"><div class="panel-head"><h2>各方法覆盖</h2><span class="subtle">飞行次数与复用次数分开</span></div><div class="table-wrap"><table id="armTable"></table></div></div>
  </section>

  <section id="metrics" class="view" role="tabpanel">
    <div class="panel"><div class="panel-head"><h2>指标拆分</h2><span class="subtle">不把规划墙钟当作飞行时间收益</span></div><div class="three-col" id="metricCards" style="margin-top:13px"></div><div class="table-wrap"><table id="separationTable"></table></div></div>
  </section>

  <section id="c-review" class="view" role="tabpanel">
    <div class="panel"><div class="panel-head"><h2>C 稳定性复核</h2><span class="subtle">5 条已有正式航线，没有新增飞行</span></div><div class="table-wrap"><table id="cTable"></table></div><div class="note" style="margin-top:14px">等时 ABC 中绝大多数航线回退到 AB。只有 `final-4via-03` 保留独立 C 轨迹。pace 的直接前序没有独立实测，所以本页不报告 C 的独立因果收益。</div></div>
  </section>

  <section id="routes" class="view" role="tabpanel">
    <div class="panel"><div class="panel-head"><h2>逐航线查看</h2><span class="subtle">选择航线和方法查看原始派生指标</span></div><div class="route-grid"><div class="route-list" id="routeList"></div><div class="route-detail" id="routeDetail"></div></div></div>
  </section>

  <div class="footer">数据源：`summary.json`、`metrics.csv`、`denominator.csv`、`arm_counts.csv`、`metric_separation.csv`、`c_stability.csv`。页面为只读展示，不改变实验记录。</div>
</main>
<script>
const DATA = __G4_DATA__;
const $ = (id) => document.getElementById(id);
const fmt = (v, d=2) => v === null || v === undefined || v === '' || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(d);
const signed = (v, d=2) => { if (v === null || v === undefined || v === '' || Number.isNaN(Number(v))) return '—'; const n=Number(v); return (n > 0 ? '+' : '') + n.toFixed(d); };
const pct = (v, d=2) => fmt(v,d) + '%';
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const metric = (name) => DATA.summary.comparisons[name];
const arm = (name) => DATA.arms.find(r => r.arm === name);
const statusPill = (value) => {
  const good = value === 'passed' || value === 'formal';
  const cls = good ? '' : (value === 'field_rejected' || value === 'parent_rejected' ? 'bad' : 'warn');
  return `<span class="pill ${cls}">${esc(value || '—')}</span>`;
};

function renderOverview() {
  const accuracy = metric('g2-ab').equal;
  const settle = metric('g2-pace').quality;
  const planning = DATA.separation.find(r => r.metric === 'planning_wall_median_ready_route');
  const ab = arm('ab');
  const pace = arm('pace');
  const cards = [
    ['G2 → AB', pct(accuracy.p95_gain_pct), '等时 P95 中位降幅', 'good'],
    ['G2 → pace', fmt(settle.saved_ms,1) + ' ms', '同质量停稳提前', 'good'],
    ['AB 通过', ab.passed + '/30', '逻辑项通过', ''],
    ['pace 通过', pace.passed + '/30', '逻辑项通过', ''],
    ['独立飞行', DATA.summary.distinct_logs + '/360', '日志 / 逻辑项', ''],
  ];
  $('kpis').innerHTML = cards.map(([label,value,sub,cls]) => `<div class="card"><div class="card-label">${label}</div><div class="card-value ${cls}">${value}</div><div class="small">${sub}</div></div>`).join('');
  $('resultBands').innerHTML = [
    ['精度', pct(accuracy.p95_gain_pct), 'G2→AB 等时，n=' + accuracy.n, 16.74, ''],
    ['停稳', fmt(settle.saved_ms,1) + ' ms', 'G2→pace 同质量，n=' + settle.n, 70, 'blue'],
    ['规划', fmt(planning.value,2) + ' s', '29 条可规划航线的墙钟中位数', 71.56, 'amber'],
  ].map(([title,value,sub,width,cls]) => `<div class="metric-band"><div class="small">${title}</div><div class="value">${value}</div><div class="small">${sub}</div><div class="bar ${cls}"><i style="width:${Math.min(100, width)}%"></i></div></div>`).join('');
  const entries = [
    ['逻辑项', DATA.summary.requested], ['通过', DATA.arms.reduce((s,r)=>s+Number(r.passed),0)], ['预检拒绝', DATA.summary.requested - DATA.arms.reduce((s,r)=>s+Number(r.passed),0)], ['轨迹复用', DATA.summary.reused]
  ];
  $('ledger').innerHTML = entries.map(([label,value]) => `<div class="ledger-item"><span class="small">${label}</span><strong>${value}</strong></div>`).join('');
}

function renderAccounting() {
  const counts = DATA.denominator;
  const total = Number(counts[0].count);
  const parts = [
    ['通过', Number(counts[1].count), 'var(--teal)'],
    ['共同几何拒绝', Number(counts[2].count), 'var(--amber)'],
    ['场地拒绝', Number(counts[3].count), 'var(--red)'],
  ];
  $('accountingChart').innerHTML = `<div style="display:flex;height:32px;border-radius:5px;overflow:hidden;background:#e9eff0">${parts.map(([label,n,color])=>`<div title="${label} ${n}" style="width:${100*n/total}%;background:${color};display:flex;align-items:center;justify-content:center;color:white;font-size:12px;font-weight:600">${n}</div>`).join('')}</div><div class="subtle" style="margin-top:7px">通过 ${parts[0][1]} · 共同几何拒绝 ${parts[1][1]} · 场地拒绝 ${parts[2][1]} · 运行时失败 0</div>`;
  $('denominatorTable').innerHTML = `<thead><tr><th>类别</th><th>数量</th><th>分母</th><th>说明</th></tr></thead><tbody>${counts.map(r=>`<tr><td>${esc(r.category)}</td><td>${r.count}</td><td>${r.denominator}</td><td style="text-align:left;color:var(--muted)">${esc(r.meaning)}</td></tr>`).join('')}</tbody>`;
  $('armTable').innerHTML = `<thead><tr><th>方法</th><th>通过</th><th>共同拒绝</th><th>场地拒绝</th><th>独立飞行</th><th>复用</th><th>回退</th></tr></thead><tbody>${DATA.arms.map(r=>`<tr><td><strong>${esc(r.arm)}</strong></td><td>${r.passed}/30</td><td>${r.parent_rejected}</td><td>${r.field_rejected}</td><td>${r.flights}</td><td>${r.reused}</td><td>${r.fallback}</td></tr>`).join('')}</tbody>`;
}

function renderPrimaryComparison() {
  const rows = DATA.primary_comparison;
  const byArm = Object.fromEntries(rows.map(row => [row.arm, row]));
  const value = (armName, field, digits, suffix='') => {
    const row = byArm[armName];
    return row && row[field] !== null ? fmt(row[field], digits) + suffix : '未记录';
  };
  const rate = (armName) => {
    const row = byArm[armName];
    return row ? `${row.n}/30 (${fmt(row.pass_rate * 100, 1)}%)` : '未记录';
  };
  const columns = ['g0', 'g2', 'ab'];
  const header = columns.map(armName => {
    const row = byArm[armName];
    return `<th><span class="method-head">${esc(row.label)}</span><span class="method-sub">通过 ${rate(armName)}</span></th>`;
  }).join('');
  const body = [
    ['规划墙钟（批次中位）', columns.map(a => value(a, 'planning_wall_s', 2, ' s'))],
    ['AirSim 跟踪时间 / 停稳确认中位', columns.map(a => value(a, 'confirm_s', 2, ' s'))],
    ['位置 RMSE 中位', columns.map(a => value(a, 'rmse_cm', 2, ' cm'))],
    ['横向误差 P95 中位', columns.map(a => value(a, 'p95_cm', 2, ' cm'))],
    ['正式通过项', columns.map(a => rate(a))],
  ].map(([label, values]) => `<tr><th scope="row">${label}</th>${values.map(v => `<td>${v}</td>`).join('')}</tr>`).join('');
  const table = `<thead><tr><th>指标</th>${header}</tr></thead><tbody>${body}</tbody>`;
  $('primaryComparisonTable').innerHTML = table;
  const abc = byArm.ab && byArm.ab.full_abc_rmse_cm !== null ? fmt(byArm.ab.full_abc_rmse_cm, 2) + ' cm' : '未记录';
  $('abcRmseNote').textContent = abc;
}

function renderMetrics() {
  const rows = DATA.separation;
  const lookup = Object.fromEntries(rows.map(r => [r.metric,r]));
  const cards = [
    ['精度收益', pct(lookup.accuracy_g2_to_ab_equal_p95_gain.value), 'G2→AB 等时 P95', 'good'],
    ['停稳收益', fmt(lookup.settling_g2_to_pace_quality_saved.value,1) + ' ms', 'G2→pace 同质量', 'good'],
    ['规划墙钟', fmt(lookup.planning_wall_median_ready_route.value,2) + ' s', '29 条 ready 航线中位数', 'warn'],
  ];
  $('metricCards').innerHTML = cards.map(([a,b,c,cls])=>`<div class="metric-band"><div class="small">${a}</div><div class="value ${cls}">${b}</div><div class="small">${c}</div></div>`).join('');
  $('separationTable').innerHTML = `<thead><tr><th>指标</th><th>数值</th><th>单位</th><th>n</th><th>来源</th></tr></thead><tbody>${rows.map(r=>`<tr><td style="text-align:left">${esc(r.metric)}</td><td>${fmt(r.value, r.unit === '%' ? 2 : 2)}</td><td>${esc(r.unit)}</td><td>${r.n}</td><td style="text-align:left;color:var(--muted)">${esc(r.source)}</td></tr>`).join('')}</tbody>`;
}

function renderC() {
  const rows = DATA.c_stability;
  $('cTable').innerHTML = `<thead><tr><th>航线</th><th>模式</th><th>是否改变</th><th>回退</th><th>候选状态</th><th>来源</th><th>预测确认变化</th><th>实测 P95</th><th>复核说明</th></tr></thead><tbody>${rows.map(r=>`<tr><td><strong>${esc(r.route)}</strong></td><td>${esc(r.mode)}</td><td>${r.changed_from_precursor === 'True' ? '<span class="pill">是</span>' : '<span class="pill warn">否</span>'}</td><td>${esc(r.candidate_fallback || '—')}</td><td>${statusPill(r.candidate_status)}</td><td>${statusPill(r.candidate_origin)}</td><td>${fmt(r.predicted_confirm_delta_ms,1)} ms</td><td>${fmt(r.measured_p95_m,3)} m</td><td style="text-align:left;white-space:normal;min-width:240px;color:var(--muted)">${esc(r.review_note)}</td></tr>`).join('')}</tbody>`;
}

function routeRows() {
  return DATA.metrics.map(r => ({...r, route: r.route || r['﻿route']}));
}
const ROUTES = [...new Set(routeRows().map(r=>r.route))];
const routeData = (route) => routeRows().filter(r => r.route === route);
function renderRoutes() {
  const list = $('routeList');
  list.innerHTML = ROUTES.map(route => {
    const rows = routeData(route);
    const via = rows.length ? Number(rows[0].route.split('-')[1].replace('via','')) : '';
    const rejected = rows.every(r => r.status !== 'passed');
    return `<button data-route="${esc(route)}"><strong>${esc(route)}</strong><span>${via ? via + ' 个中间点' : ''} · ${rejected ? '预检拒绝' : '含通过记录'}</span></button>`;
  }).join('');
  list.querySelectorAll('button').forEach(button => button.addEventListener('click', () => showRoute(button.dataset.route)));
  showRoute(ROUTES[0]);
}
function showRoute(route) {
  document.querySelectorAll('#routeList button').forEach(button => button.classList.toggle('active', button.dataset.route === route));
  const rows = routeData(route);
  const arms = [...new Set(rows.map(r => r.arm))];
  $('routeDetail').innerHTML = `<div class="detail-title"><div><h3>${esc(route)}</h3><div class="subtle">${rows.length} 个方法记录 · 选择方法查看详情</div></div><label>方法<select id="armSelect">${arms.map(a=>`<option value="${esc(a)}">${esc(a)}</option>`).join('')}</select></label></div><div id="routeMetrics" style="margin-top:10px"></div>`;
  $('armSelect').addEventListener('change', () => showArm(route, $('armSelect').value));
  showArm(route, arms[0]);
}
function showArm(route, method) {
  const row = routeData(route).find(r => r.arm === method);
  if (!row) return;
  const cells = [
    ['状态', statusPill(row.status)], ['来源', statusPill(row.origin)], ['P95', fmt(row.p95_m,3) + ' m'], ['RMSE', fmt(row.rmse_m,3) + ' m'],
    ['峰值误差', fmt(row.peak_m,3) + ' m'], ['确认', fmt(row.confirm_s,3) + ' s'], ['指令到确认', fmt(row.command_to_confirm_wall_s,3) + ' s'], ['回退', esc(row.fallback || '—')],
  ];
  $('routeMetrics').innerHTML = `<div class="detail-grid">${cells.map(([k,v])=>`<div class="detail-box"><span class="small">${k}</span><strong>${v}</strong></div>`).join('')}</div><div class="note" style="margin-top:12px">参考时长 ${fmt(row.duration_s,3)} s · 最大采样间隔 ${fmt(row.max_gap_s,3)} s · 规划墙钟 ${fmt(row.planning_wall_s,2)} s · 复用来源 ${esc(row.source_arm || method)}</div>`;
}

document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(t => t.setAttribute('aria-selected', String(t === tab)));
  document.querySelectorAll('.view').forEach(view => view.classList.toggle('active', view.id === tab.dataset.view));
}));
renderOverview();
renderPrimaryComparison();
renderAccounting();
renderMetrics();
renderC();
renderRoutes();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()
