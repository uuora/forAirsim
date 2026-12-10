"""Freeze the 30 random small-field presets and their offline reference checks."""
import json
from collections import Counter

import numpy as np

from dual_target_control.small_field import reference_checks
from fast_panel import ROOT, configuration, read
from fast_reference import GEOMETRIES, decode, ordinary_plan


SEED = 20261202
GROUPS = (3, 4, 5)
PER_GROUP = 10
POINT_BOUNDS_M = [[1., 1., .65], [7., 7., 1.95]]
LEG_RANGE_M = [1.5, 3.8]
MAX_TURN_DEG = 115.
NONADJACENT_SPACING_M = .85
REFERENCE_BOX_M = [[.50, .50, .25], [7.50, 7.50, 2.15]]


def draw_route(rng, start, via_count):
    chain = [np.asarray(start)]
    min_turn_cosine = np.cos(np.deg2rad(MAX_TURN_DEG))
    for _ in range(via_count + 1):
        candidates = rng.uniform(*POINT_BOUNDS_M, (96, 3)).round(2)
        legs = candidates - chain[-1]
        lengths = np.linalg.norm(legs, axis=1)
        valid = (LEG_RANGE_M[0] <= lengths) & (lengths <= LEG_RANGE_M[1])
        if len(chain) > 1:
            incoming = chain[-1] - chain[-2]
            valid &= legs @ incoming >= min_turn_cosine * lengths * np.linalg.norm(incoming)
            separations = np.linalg.norm(candidates[:, None, :] - chain[:-1], axis=2)
            valid &= separations.min(axis=1) >= NONADJACENT_SPACING_M
        indices = np.flatnonzero(valid)
        if not len(indices):
            return None
        chain.append(candidates[indices[0]])
    return np.asarray(chain[1:]).tolist()


def check_references(points):
    spec = configuration('pass', 'hermite', 'ordinary', points=points)['curve_experiment']['plan']['route']
    lower, upper = map(np.asarray, REFERENCE_BOX_M)
    checks = {}
    for geometry in GEOMETRIES:
        try:
            plan = ordinary_plan(spec, geometry)
        except ValueError as error:
            if geometry == 'minimum-snap' and str(error).startswith('最小 snap 规划在八次'):
                return 'minimum_snap_limits', {}, None
            raise
        curve = decode(plan)
        result = reference_checks(curve)
        speed = min(event['reference_speed_mps'] for event in curve.waypoint_times[:-1])
        if (not result['passed'] or np.any(result['min_position_zup_m'] < lower)
                or np.any(result['max_position_zup_m'] > upper)):
            return 'reference_limits', {}, None
        if geometry == 'hermite':
            hermite = curve
        checks[geometry] = dict(result, duration_s=curve.duration_s,
                                min_via_speed_mps=speed)
    return None, checks, hermite


def plot_routes(path, start, bounds, presets, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lower, upper = np.asarray(bounds)
    fig = plt.figure(figsize=(14, 15), facecolor='#f8fafc')
    fig.subplots_adjust(left=.025, right=.975, top=.925, bottom=.047, wspace=.08, hspace=.32)
    colors = ['#0369a1', '#0f766e', '#6d28d9']
    for i, (name, data) in enumerate(presets.items(), start=1):
        curve = curves[name]
        line = curve.sample(np.linspace(0., curve.duration_s, 400))
        points = np.asarray([start, *data['waypoints'], data['goal']])
        color = colors[(i - 1) // PER_GROUP]
        ax = fig.add_subplot(6, 5, i, projection='3d', computed_zorder=False)
        ax.set_proj_type('ortho')
        ax.view_init(elev=28, azim=-59)
        ax.set_box_aspect(upper - lower, zoom=1.04)
        ax.set_facecolor('#f8fafc')
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]),
               xticks=(0, 4, 8), yticks=(0, 4, 8), zticks=(0, 2.5))
        ax.tick_params(labelsize=6, pad=-1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.92, .95, .98, .42))
        ax.plot(*line.T, color=color, linewidth=1.55, zorder=2)
        ax.scatter(*points[1:-1].T, s=23, color='white', edgecolor=color, depthshade=False, zorder=3)
        ax.scatter(*points[0], s=27, marker='s', color='#f59e0b', depthshade=False, zorder=4)
        ax.scatter(*points[-1], s=31, marker='D', color='#e11d48', depthshade=False, zorder=4)
        for j, point in enumerate(points[1:-1], start=1):
            ax.text(*point, f'  {j}', color='#0f172a', fontsize=7, zorder=5)
        count, number = name.split('-')[1:]
        ax.set_title(f'{count[0]} intermediate points  /  {number}', color=color, fontsize=10, fontweight='bold', pad=1)
    fig.text(.035, .973, '30 random flight routes', fontsize=25, fontweight='bold', color='#0f172a')
    fig.text(.035, .949, 'Hermite references · Common start (4, 4, 0.50) m · Field 8 × 8 × 2.5 m',
             fontsize=12, color='#475569')
    fig.text(.035, .028, 'Orange square   Start     ·     Numbered circle   Intermediate waypoint'
                         '     ·     Red diamond   Goal     ·     All axes in metres',
             fontsize=11, color='#475569')
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    field = read(ROOT / 'configs/small_field.json')
    start = field['start']
    config_path = ROOT / 'configs/small_field_routes.json'
    existing = read(config_path)
    rng = np.random.default_rng(SEED)
    presets, routes, curves = {}, {}, {}
    rejected = Counter()
    for via_count in GROUPS:
        accepted = 0
        for _ in range(5000):
            points = draw_route(rng, start, via_count)
            if points is None:
                rejected['waypoint_sampling'] += 1
                continue
            reason, checks, curve = check_references(points)
            if reason:
                rejected[reason] += 1
                continue
            accepted += 1
            name = f'random-{via_count}via-{accepted:02d}'
            presets[name] = dict(label=f'随机 {via_count} 个中间点 · {accepted:02d}',
                                 waypoints=points[:-1], goal=points[-1])
            routes[name] = dict(**presets[name], reference_checks=checks)
            curves[name] = curve
            if accepted == PER_GROUP:
                break
        if accepted != PER_GROUP:
            raise RuntimeError(f'仅生成 {accepted} 条含 {via_count} 个中间航点的路线')

    conflicts = [name for name in presets if name in existing and existing[name] != presets[name]]
    if conflicts:
        raise ValueError(f'预设文件已含不同坐标的随机航线：{conflicts}')
    report = ROOT / 'reports' / f'small_field_random_routes_{SEED}_separate_goal'
    report.mkdir(parents=True, exist_ok=True)
    receipt = dict(seed=SEED, start_zup_m=start, launch_zup_m=field['launch'],
                   field_bounds_zup_m=field['bounds_zup_m'], point_bounds_zup_m=POINT_BOUNDS_M,
                   adjacent_3d_distance_range_m=LEG_RANGE_M, max_turn_deg=MAX_TURN_DEG,
                   nonadjacent_spacing_m=NONADJACENT_SPACING_M, reference_box_zup_m=REFERENCE_BOX_M,
                   routes_per_group=PER_GROUP, intermediate_waypoint_counts=GROUPS,
                   waypoints_include_final=False, rejected=dict(rejected),
                   scope='Offline ordinary reference checks', routes=routes)
    (report / 'reference_checks.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    plot_routes(report / 'routes_3d.png', start, field['bounds_zup_m'], presets, curves)
    config_path.write_text(json.dumps(existing | presets, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
