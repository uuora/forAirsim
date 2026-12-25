"""Qt5 baseline selection, live tracking and timestamped flight playback."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PyQt5.QtCore import Qt,QTimer,QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QApplication,QComboBox,QHBoxLayout,QLabel,QLineEdit,QMainWindow,
                             QPushButton,QSlider,QVBoxLayout,QWidget)

from dual_target_control.small_field_live import SmallFieldRuntime
from dual_target_control.dynamics import generic_quadx_model
from dual_target_control.small_field import centered_vehicle_bounds
from dual_target_control.route_view import RouteFlightView
from dual_target_control.ui import STATUS_LABELS
from dual_target_control.simulator import ROOT, SMALL_FIELD_MAP
from trajectory_research.baselines import METHODS, build_plans
from trajectory_research.toppquad import SUFFIX, retime_plan


EXPERIMENTS_PATH = ROOT / "configs/baseline_experiments.json"
ROUTE_PRESETS_PATH = ROOT / "configs/small_field_routes.json"

HISTORICAL_BASELINES = {
    "quartic-bspline": "四次 B 样条",
    "quartic-bspline-minsnap": "四次 B 样条 MinSnap",
}


HISTORICAL_GEOMETRIES = {
    "hermite": "Hermite",
    "bezier": "Bézier",
    "bspline": "七次 B 样条",
    "minimum-snap": "四次 B 样条 · 最小 snap",
    "ph-quintic": "三维 C² 五次 PH 样条",
    "alternating-peak": "交替峰值优化",
    "polynomial-min-time": "分段多项式 · 最短时间规划",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_experiments():
    experiments = read(EXPERIMENTS_PATH)
    start = read(ROOT / "configs/small_field.json")["start"]
    routes = {
        name: dict(label=route["label"], start=start, waypoints=[*route["waypoints"], route["goal"]], seed=None)
        for name, route in read(ROUTE_PRESETS_PATH).items()
    }
    previous_routes = {name: dict(route, label=f"早期{route['label']}")
                       for name, route in experiments["routes"].items()}
    return dict(experiments, routes={**routes, **previous_routes})


def configuration(points=None, start=None):
    field = read(ROOT / "configs/small_field.json")
    ue_visualization = field.pop("ue_visualization")
    field["vehicle_bounds_frd_m"] = centered_vehicle_bounds(field["vehicle_dimensions_m"])
    if points is not None:
        field["waypoints"] = points
    if start is not None:
        field["start"] = start
    limits = field["command_limits"]
    cfg = read(ROOT / "configs/dual_target_control.json")
    if os.environ.get("AIRSIM_RANDOM_TELEMETRY") == "1":
        cfg["rotor_telemetry"] = True
    cfg["preparation"] = dict(task={"start": field["start"], "points": field["waypoints"]},
                              align_start_heading=True)
    cfg["curve_experiment"] = {"auto_show_scene": True}
    cfg["geometric_tracking"] = dict(kp=[2., 2., 3.], kv=[2.2, 2.2, 2.5], gravity=9.80665,
                                     hover_throttle=.4, min_throttle=.08, max_throttle=.8,
                                     max_acceleration=5., max_tilt_rad=math.radians(field["max_tilt_deg"]))
    lower, upper = field["bounds_zup_m"]
    cfg["small_field"] = field
    cfg["ue_visualization"] = ue_visualization
    cfg["control"].update(
        max_speed=limits["max_speed_mps"], max_acceleration=limits["max_slew_mps2"],
        x_min=lower[0], x_max=upper[0], y_min=lower[1], y_max=upper[1],
        height_min=lower[2], height_max=upper[2], margin=0.,
        arrival_radius=field["waypoint_radius_m"], target_distance_min=0., target_distance_max=0.,
        max_yaw_rate_deg=field["max_yaw_rate_deg_s"], control_hz=field["control_hz"],
    )
    cfg["airsim"].update(initial_height=field["start"][2], aim_camera=False, map=SMALL_FIELD_MAP,
                         settings="configs/small_field_airsim_settings.json")
    return cfg


def combo(items):
    box=QComboBox()
    for label,value in items:
        box.addItem(label,value)
    return box


class Panel(QMainWindow):
    def __init__(self, experiments):
        super().__init__()
        self.route_presets = experiments["routes"]
        self.seed = experiments["seed"]
        self.plans = {}
        self.base_plan = None
        self.plan_error = ""
        self.plan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="toppquad")
        self.plan_job = None
        self.last_result_dir = None
        self.resize(1060, 760)
        # RouteMilestones requires at least one destination. Seed the runtime
        # with the first catalog route, then let the selection callback replace
        # it with the user's choice.
        first_route = next(iter(self.route_presets.values()), None)
        self.cfg = (configuration(first_route["waypoints"], first_route["start"])
                    if first_route else configuration())
        lower, upper = self.cfg["small_field"]["bounds_zup_m"]
        title = " × ".join(f"{hi-lo:g}" for lo, hi in zip(lower, upper)) + " m"
        self.setWindowTitle(f"AirSim 轨迹实验 · {title}")
        self.runtime = SmallFieldRuntime(self.cfg)
        self.replay=None
        self.feedback=""
        self.closing=False
        widget=QWidget();self.setCentralWidget(widget);layout=QVBoxLayout(widget)
        row=QHBoxLayout();layout.addLayout(row)
        self.route_choice = combo([(route["label"], name) for name, route in self.route_presets.items()])
        row.addWidget(self.route_choice)
        self.method_choice = combo([(label, name) for name, label in METHODS.items()])
        row.addWidget(self.method_choice)
        self.timing_choice = combo([("基线计时", "baseline"), ("TOPPQuad", "toppquad")])
        row.addWidget(self.timing_choice)
        self.solve_button = QPushButton("计算 TOPPQuad")
        self.solve_button.setEnabled(False)
        self.solve_button.clicked.connect(self.solve_timing)
        row.addWidget(self.solve_button)
        row.addStretch()
        self.launch=QPushButton("启动 / 连接 AirSim");row.addWidget(self.launch)
        self.launch.clicked.connect(self.launch_sim)
        show=QPushButton("显示 UE 场景");row.addWidget(show);show.clicked.connect(self.runtime.show_scene)
        task=self.cfg["preparation"]["task"]; edit=QHBoxLayout();layout.addLayout(edit)
        self.start=QLineEdit(json.dumps(task["start"]));self.start.setMaximumWidth(150)
        self.points=QLineEdit(json.dumps(task["points"]))
        self.start.setReadOnly(True)
        self.points.setReadOnly(True)
        edit.addWidget(QLabel("起点 S [X,Y,Z]"));edit.addWidget(self.start)
        self.points_label = QLabel("航点 → 终点（米）")
        edit.addWidget(self.points_label);edit.addWidget(self.points)
        self.start_button=QPushButton("开始所选飞行");edit.addWidget(self.start_button)
        self.stop_button=QPushButton("停止并降落");edit.addWidget(self.stop_button)
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_flight)
        self.stop_button.clicked.connect(self.runtime.stop)
        self.route_choice.currentIndexChanged.connect(self.apply_selection)
        self.method_choice.currentIndexChanged.connect(self.apply_selection)
        self.timing_choice.currentIndexChanged.connect(self.apply_selection)
        self.view=RouteFlightView(self.cfg);layout.addWidget(self.view,1)
        self.status=QLabel("待启动");self.status.setWordWrap(True);layout.addWidget(self.status)
        history=QHBoxLayout();layout.addLayout(history)
        self.records=QComboBox();self.records.setMinimumContentsLength(26)
        history.addWidget(QLabel("本项目飞行记录"));history.addWidget(self.records,1)
        self.play=QPushButton("回放");self.play.clicked.connect(self.toggle_replay);history.addWidget(self.play)
        self.slider=QSlider(Qt.Horizontal);self.slider.setEnabled(False);self.slider.sliderMoved.connect(self.seek);history.addWidget(self.slider,1)
        folder=QPushButton("打开数据");folder.clicked.connect(self.open_record);history.addWidget(folder)
        self.records.currentIndexChanged.connect(self.clear_replay)
        self.refresh_records()
        self.apply_selection()
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(50)

    def apply_selection(self):
        self.clear_replay()
        name = self.route_choice.currentData()
        route = self.route_presets.get(name)
        if route is None:
            self.start.setText("等待生成随机场景")
            self.points.setText("等待生成随机场景")
            self.points_label.setText("航点 → 终点")
            self.base_plan = None
            self.plan_error = "当前没有加载实验场景，请先生成新的随机点集。"
            self.feedback = self.plan_error
            self.start_button.setEnabled(False)
            self.solve_button.setEnabled(False)
            self.runtime.configure(self.cfg)
            self.status.setText(self.plan_error)
            return
        self.start.setText(json.dumps(route["start"]))
        points = json.dumps(route["waypoints"])
        self.points.setText(points)
        self.points.setToolTip(points)
        self.points_label.setText(f"{len(route['waypoints']) - 1} 个航点 → 终点（米）")
        self.cfg = configuration(route["waypoints"], route["start"])
        section = self.cfg["curve_experiment"]
        section["baseline_experiment_id"] = name
        self.plan_error = ""
        self.base_plan = None
        self.feedback = ""
        self.start_button.setEnabled(False)
        try:
            if name not in self.plans:
                self.plans[name] = build_plans(self.cfg["small_field"], name, route.get("seed", self.seed),
                                               require_feasible=False)
            base = self.plans[name][self.method_choice.currentData()]
            checks = base["baseline"]["reference_checks"]
            if checks["passed"]:
                self.base_plan = base
                if self.timing_choice.currentData() == "baseline":
                    section["plan"] = base
            elif not checks["inside_field"]:
                self.plan_error = "所选基线的参考轨迹超出场地，未通过预检。"
            else:
                self.plan_error = "所选基线的参考轨迹未通过速度、加速度或终速预检。"
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.plan_error = f"参考轨迹生成失败：{exc}"
        self.runtime.configure(self.cfg)

    def can_solve(self, snapshot):
        return (not self.closing and not self.busy(snapshot) and self.plan_job is None
                and self.replay is None and snapshot["connected"] and bool(snapshot.get("dynamics"))
                and self.timing_choice.currentData() == "toppquad"
                and self.base_plan is not None
                and "plan" not in self.cfg["curve_experiment"])

    def solve_timing(self):
        snapshot = self.runtime.snapshot()
        if not self.can_solve(snapshot):
            return
        self.plan_error = ""
        self.feedback = "正在计算 TOPPQuad…"
        self.plan_job = self.plan_executor.submit(retime_plan, self.base_plan, generic_quadx_model(snapshot["dynamics"]))
        self.tick()

    def collect_timing(self):
        if self.plan_job is None or not self.plan_job.done():
            return
        job, self.plan_job = self.plan_job, None
        if self.closing:
            return
        try:
            plan = job.result()
        except Exception as error:
            self.plan_error = f"TOPPQuad 规划失败：{error}"
            return
        self.cfg["curve_experiment"]["plan"] = plan
        self.runtime.configure(self.cfg)
        receipt = plan["toppquad"]
        duration = plan["waypoint_times"][-1]["arrival_time_s"]
        self.feedback = (f"TOPPQuad 求解参考 {receipt['times_s'][-1]:.3f} s，"
                         f"执行参考 {duration:.3f} s，规划 {receipt['planning_wall_s']:.2f} s")

    def can_start(self, snapshot):
        section = self.cfg["curve_experiment"]
        applied = snapshot["config"]["curve_experiment"]
        return (not self.closing and self.replay is None and bool(section.get("plan"))
                and applied.get("plan") == section["plan"] and snapshot["connected"]
                and not self.busy(snapshot))

    @staticmethod
    def busy(snapshot):
        return (snapshot["running"] or snapshot.get("flight_start_pending", False)
                or snapshot["status"] in {"BUILDING", "LAUNCHING", "CONNECTING", "CONFIGURING", "STARTING"})

    def start_flight(self):
        if self.can_start(self.runtime.snapshot()):
            self.start_button.setEnabled(False)
            self.runtime.start()

    def refresh_records(self):
        self.records.clear()
        for p in sorted((ROOT/"logs").glob("dual_target_airsim_*/summary.json"),reverse=True):
            try:
                r = read(p)
            except (OSError,KeyError,ValueError):
                continue
            if not r.get("config", {}).get("small_field"):
                continue
            accepted=r.get("metrics") or {}
            result="通过" if r.get("outcome")=="COMPLETED" and accepted.get("task_success") else "未通过"
            method_id = str(r.get("method") or "未知方法")
            stamp = p.parent.name.removeprefix("dual_target_airsim_")
            base_id = method_id.removesuffix(SUFFIX)
            baseline_label = METHODS.get(base_id) or HISTORICAL_BASELINES.get(method_id)
            if baseline_label:
                if method_id.endswith(SUFFIX):
                    baseline_label += " + TOPPQuad"
                experiment = r["config"]["curve_experiment"]["baseline_experiment_id"]
                route = self.route_presets.get(experiment, {})
                self.records.addItem(f"{stamp}  {route.get('label', experiment)} / {baseline_label}  {result}",
                                     str(p.parent))
                continue
            geometry, _, arm = method_id.rpartition("_")
            if not geometry:
                geometry, arm = arm, ""
            method = {"ordinary": "普通基线", "toppquad": "自动调整 TOPPQuad",
                      "toppquad-full": "完整 TOPPQuad", "toppquad-fixed": "TOPPQuad 固定比例",
                      "toppquad-original": "原版 TOPPQuad"}.get(arm, arm)
            curve_label = HISTORICAL_GEOMETRIES.get(geometry, geometry.title())
            self.records.addItem(f"{stamp}  {curve_label} / {method}  {result}", str(p.parent))

    def clear_replay(self):
        self.replay=None
        self.feedback=""
        self.play.setText("回放")
        self.slider.setEnabled(False)

    def open_record(self):
        path=self.records.currentData() or str(ROOT/"logs")
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def launch_sim(self):
        self.clear_replay()
        self.runtime.start_simulator()

    def toggle_replay(self):
        if self.busy(self.runtime.snapshot()):return
        if self.replay is not None:
            self.replay["playing"]=not self.replay["playing"]
            if self.slider.value()>=self.slider.maximum():self.slider.setValue(0)
            self.seek(self.slider.value());self.play.setText("暂停" if self.replay["playing"] else "继续");return
        directory=self.records.currentData()
        if not directory:return
        p=Path(directory);states=p/"live_states.jsonl"
        if not states.is_file():
            self.feedback="这次记录没有执行样本"
            return
        try:
            with states.open(encoding="utf8") as f: rows=[json.loads(line)["state"] for line in f if line.strip()]
            cfg=read(p/"config.json")
        except (OSError,KeyError,ValueError) as exc:
            self.feedback=str(exc)
            return
        if not rows:
            self.feedback="这次记录没有执行样本"
            return
        self.feedback=""
        self.replay=dict(rows=rows,times=[r["reference_elapsed_s"] for r in rows],cfg=cfg,playing=True,origin=time.monotonic(),
                         path=[r["reference_position_zup_m"] for r in rows],trail=[r["position_zup_m"] for r in rows])
        self.slider.setRange(0,len(rows)-1);self.slider.setValue(0);self.slider.setEnabled(True);self.play.setText("暂停")

    def seek(self,i):
        if self.replay:self.replay["origin"]=time.monotonic()-self.replay["times"][i]

    def tick(self):
        self.collect_timing()
        snap=self.runtime.snapshot()
        if snap.get("result_ready") and snap["run_dir"] and snap["run_dir"] != self.last_result_dir:
            if (Path(snap["run_dir"]) / "summary.json").is_file():
                self.last_result_dir = snap["run_dir"]
                self.refresh_records()
                self.records.setCurrentIndex(self.records.findData(self.last_result_dir))
        busy = self.busy(snap) or self.plan_job is not None
        self.launch.setEnabled(not busy)
        self.route_choice.setEnabled(not busy)
        self.method_choice.setEnabled(not busy)
        self.timing_choice.setEnabled(not busy)
        self.solve_button.setEnabled(self.can_solve(snap))
        self.play.setEnabled(not busy)
        self.stop_button.setEnabled(snap["running"] or snap.get("flight_start_pending", False))
        self.start_button.setEnabled(self.can_start(snap))
        if self.replay is not None:
            rep=self.replay
            if rep["playing"]:
                i=max(0,bisect_right(rep["times"],time.monotonic()-rep["origin"])-1)
                self.slider.setValue(i)
                if i==len(rep["times"])-1:rep["playing"]=False;self.play.setText("重播")
            i=self.slider.value();s=rep["rows"][i]
            self.view.set_snapshot(dict(config=rep["cfg"],connected=True,position=s["position_zup_m"],yaw=s["yaw_rad"],
                                        velocity=s["velocity_zup_mps"],trail=rep["trail"][:i+1],planned_path=rep["path"]))
            self.status.setText(f"实测回放　{rep['times'][i]:.2f} s　速度 {math.hypot(*s['velocity_zup_mps']):.2f} m/s")
        else:
            self.view.set_snapshot(snap)
            status = f"{STATUS_LABELS.get(snap['status'].lower(),snap['status'])}　{snap['message']}"
            if snap["status"] == "RUNNING":
                status += (f"　{snap['reference_elapsed_s']:.2f} s"
                           f"　速度 {math.hypot(*snap['velocity']):.2f} m/s"
                           f"　加速度 {snap.get('acceleration_mps2', 0.):.2f} m/s²"
                           f"　位置误差 {snap.get('position_error_m', 0.):.3f} m")
            self.status.setText(status if self.busy(snap) or snap["status"] in {"FAILED", "STOPPED"}
                                else self.plan_error or self.feedback or status)

    def closeEvent(self,event):
        if not self.closing:
            self.closing=True;self.runtime.shutdown()
            self.plan_executor.shutdown(wait=False, cancel_futures=True)
        if (self.plan_job is not None and not self.plan_job.done()) or not self.runtime.wait_closed(0):
            event.ignore();QTimer.singleShot(250,self.close);return
        self.timer.stop();event.accept()


def main():
    parser = argparse.ArgumentParser()
    experiments = load_experiments()
    parser.add_argument("--check", action="store_true")
    # Accept the flag used by prior small-field flight commands.
    parser.add_argument("--small-field", action="store_true", help=argparse.SUPPRESS)
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--replay", type=Path, metavar="RUN_DIRECTORY")
    route.add_argument("--route-preset", choices=tuple(experiments["routes"]), help="Load a baseline experiment")
    parser.set_defaults(route_preset=None)
    args = parser.parse_args()
    if args.check and args.replay:
        parser.error("--check cannot start playback")
    if args.check:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication(sys.argv[:1])
    panel = Panel(experiments)
    if args.route_preset:
        panel.route_choice.setCurrentIndex(panel.route_choice.findData(args.route_preset))
    panel.show()
    # Preserve the original one-click workflow. The panel still owns the
    # simulator lifecycle, while check and replay modes remain non-launching.
    if not args.check and not args.replay:
        QTimer.singleShot(0, panel.launch_sim)
    if args.check:
        assert not panel.runtime.snapshot()["connected"]
        assert not panel.start_button.isEnabled()
        assert panel.route_choice.count() == len(experiments["routes"])
        assert len(panel.plans[panel.route_choice.currentData()]) == len(METHODS)
        QTimer.singleShot(100, panel.close)
    if args.replay:
        index=panel.records.findData(str(args.replay.resolve()))
        if index<0:
            panel.runtime.shutdown()
            panel.runtime.wait_closed(5)
            parser.error("所选目录不在本项目飞行记录中")
        panel.records.setCurrentIndex(index)
        QTimer.singleShot(150,panel.toggle_replay)
    return app.exec_()


if __name__=="__main__":
    raise SystemExit(main())
