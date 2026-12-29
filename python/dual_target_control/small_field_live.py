"""Real-time tracking acceptance for the small AirSim field."""
from bisect import bisect_left
import json
from math import ceil, hypot
from operator import itemgetter
from pathlib import Path
import time

import numpy as np

from .prepared_route_live import PreparedRouteRuntime
from .dynamics import generic_quadx_model
from .geometric_control import track_zup
from .runtime import from_ned, wrap_angle
from .simulator import ROOT, SMALL_FIELD_PAWN_KEY, small_field_pawn_assets
from .small_field import (SPEED_PROTOCOL_REVISION, SPEED_LIMIT_MPS, valid_speed_policy,
                          centered_vehicle_bounds, expected_dynamics,
                          flight_metrics, inside_field, reference_checks, start_tangent_yaw,
                          target_distance, terminal_hold, total_tilt_deg)


class SmallFieldRuntime(PreparedRouteRuntime):
    protocol_revision = SPEED_PROTOCOL_REVISION
    _local_ground_origin_zup = np.zeros(3)
    additional_source_paths = PreparedRouteRuntime.additional_source_paths + [
        Path(__file__), Path(__file__).with_name("small_field.py"), ROOT / "configs/small_field.json",
        ROOT / "python/fast_panel.py", ROOT / "configs/small_field_airsim_settings.json",
        ROOT / "scripts/unreal/build_drone_control_overview.py",
        ROOT / "scripts/unreal/build_small_field_visuals.py",
        ROOT / "python/trajectory_research/baselines.py", ROOT / "python/trajectory_research/spatial_ph.py",
        ROOT / "python/trajectory_research/toppquad.py", Path(__file__).with_name("dynamics.py"),
        ROOT / "configs/baseline_experiments.json",
        Path(__file__).with_name("geometric_control.py"),
    ]

    @property
    def rules(self):
        return self.config["small_field"]

    def _connect(self):
        super()._connect()
        try:
            settings = json.loads(self._client.getSettingsString())
            vehicle = settings.get("Vehicles", {}).get(self.vehicle_name, {})
            if vehicle.get("VehicleType") != "SimpleFlight" or settings.get("Recording", {}).get("Enabled") is not False:
                raise RuntimeError("本实验要求 SimpleFlight 并关闭自动录制")
            if not expected_dynamics(self._dynamics):
                raise RuntimeError("AirSim 实际动力回执与小场地配置不符")
            self._verify_collision_body(settings, vehicle)
        except Exception:
            self._publish(connected=False)
            raise

    def start(self):
        self._publish(flight_start_pending=True)
        super().start()

    def _handle(self, command, value):
        try:
            super()._handle(command, value)
        finally:
            if command == "start":
                self._publish(flight_start_pending=False)

    def _verify_collision_body(self, settings, vehicle):
        recipe = small_field_pawn_assets(self.config)
        collision = recipe['collision']
        pawn_class = collision['pawn_class']
        if (vehicle.get('PawnPath') != SMALL_FIELD_PAWN_KEY or vehicle.get('EnableCollisions') is not True
                or settings.get('PawnPaths', {}).get(SMALL_FIELD_PAWN_KEY, {}).get('PawnBP') != f"Class'{pawn_class}'"
                or self.rules['vehicle_bounds_frd_m'] != centered_vehicle_bounds(recipe['dimensions_m'])):
            raise RuntimeError('当前 AirSim 未加载与航点验收一致的机体，请重新启动小场地仿真。')
        level = self.config['airsim']['map']
        pawn = f"{level}.{level.rsplit('/', 1)[-1]}:PersistentLevel.{self.vehicle_name}"
        class_name = pawn_class.rsplit('.', 1)[-1]
        commands = {
            f'getall {class_name} RootComponent': f'{class_name} {pawn}.RootComponent = BodyMesh',
            f'getall StaticMeshComponent StaticMesh outer={self.vehicle_name}':
                f"StaticMeshComponent {pawn}.BodyMesh.StaticMesh = StaticMesh'{collision['mesh']}'",
        }
        log = Path(self._dynamics['log'])
        offset = log.stat().st_size
        for command in commands:
            if not self._client.simRunConsoleCommand(command):
                raise RuntimeError('UE 未接收机体根组件查询。')
        scale = self._client.simGetObjectScale(self.vehicle_name)
        scale_xyz = [scale.x_val, scale.y_val, scale.z_val]
        if scale_xyz != [1., 1., 1.]:
            raise RuntimeError('UE 正在运行的无人机缩放与机体资产不一致。')
        deadline = time.monotonic() + 1.
        while True:
            with log.open('rb') as stream:
                stream.seek(offset)
                rows = stream.read().decode('utf-8', errors='replace').splitlines()
            evidence = [row for row in rows if any(row.rstrip().endswith(value) for value in commands.values())]
            if all(any(row.rstrip().endswith(value) for row in evidence) for value in commands.values()):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('UE 正在运行的无人机根组件或碰撞网格未通过核验。')
            time.sleep(.025)
        self.config['small_field_pawn'] = dict(dimensions_m=recipe['dimensions_m'],
                                              collision=collision, asset_sha256=recipe['asset_sha256'])
        self._collision_receipt = dict(pid=self._dynamics['pid'], actor=pawn, actor_scale=scale_xyz,
                                       evidence=evidence, **self.config['small_field_pawn'])

    def _calibrate_position_frame(self, state):
        floor = self._client.simGetObjectPose('DC_VisibleFloor').position
        thickness = self._client.simGetObjectScale('DC_VisibleFloor').z_val
        drone = self._client.simGetObjectPose(self.vehicle_name).position
        local = state.kinematics_estimated.position
        lower, upper = np.asarray(self.rules['bounds_zup_m'])
        ground_z = floor.z_val - thickness / 2
        # AirSim's global position is in metres, relative to the PlayerStart.
        ground_x, ground_y = (lower[:2] + upper[:2]) / 2
        self.ground_origin_global_ned = np.array([floor.x_val - ground_x, floor.y_val - ground_y, ground_z])
        local_to_global = np.array([drone.x_val - local.x_val, drone.y_val - local.y_val, drone.z_val - local.z_val])
        self._local_ground_origin_zup = (self.ground_origin_global_ned - local_to_global) * [1, 1, -1]
        if not np.isfinite(self._local_ground_origin_zup).all() or thickness <= 0:
            raise RuntimeError('无法读取小场地地面原点。')

    def _position_zup(self, ned_position):
        return super()._position_zup(ned_position) - self._local_ground_origin_zup

    def _start(self):
        if not self.config.get("curve_experiment", {}).get("plan"):
            raise RuntimeError("请先接入参考轨迹。")
        if self._active or self._flight_owned:
            return
        self._validate_speed_policy(self.config["curve_experiment"]["plan"])
        if self.mode == 'airsim':
            if self._client is None:
                self._connect()
            state = self._client.getMultirotorState(vehicle_name=self.vehicle_name)
            p = self._position_zup(state.kinematics_estimated.position)
            if np.linalg.norm(p[:2] - self.rules['launch'][:2]) > self.rules['preparation']['position_m']:
                if (state.landed_state != self._airsim.LandedState.Landed
                        or self._client.isApiControlEnabled(vehicle_name=self.vehicle_name)
                        or self._process is None or self._process.poll() is not None):
                    raise RuntimeError('当前仿真无法从设定起飞点重新起飞。')
                self._publish('LAUNCHING', '已落地，正在重开场景以回到起飞点。', connected=False)
                if self._scene is not None:
                    if not self._scene.close(timeout=8):
                        raise RuntimeError('观察线程尚未关闭。')
                    self._scene = None
                self._process.terminate()
                self._process.wait(timeout=10)
                for client in (self._client, self._lifecycle):
                    client.client.close()
                self._client = self._lifecycle = self._process = None
                self._observer_initialized_pid = None
                super()._handle('simulator', None)
            timing = self.config["curve_experiment"]["plan"].get("toppquad")
            if timing is not None and timing["dynamics_model"] != generic_quadx_model(self._dynamics):
                raise RuntimeError("当前 AirSim 动力参数已变化，请重新计算 TOPPQuad。")
            self._wait_for_ground_start()
        super()._start()

    def _wait_for_ground_start(self):
        deadline = time.monotonic() + 5.
        limits = self.rules['preparation']
        consecutive = 0
        last_stamp = None
        while time.monotonic() < deadline and not self._stop_requested.is_set():
            p, v, _, _ = self._read_state()
            stamp = self._last_state.timestamp
            if stamp != last_stamp:
                collision = self._client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
                ready = (self._last_state.landed_state == self._airsim.LandedState.Landed
                         and collision.object_name == 'DC_CollisionFloor' and collision.normal.z_val < -.7
                         and np.linalg.norm(p - self._position_zup(collision.position)) < .3
                         and np.linalg.norm(p[:2] - self.rules['launch'][:2]) <= limits['position_m']
                         and np.linalg.norm(v) <= limits['speed_mps'])
                consecutive = consecutive + 1 if ready else 0
                if consecutive >= limits['samples']:
                    impact = self._position_zup(collision.impact_point)
                    self._ground_start = dict(sim_timestamp_ns=int(stamp), position_zup_m=p.tolist(),
                                              velocity_zup_mps=v.tolist(), contact=collision.object_name,
                                              impact_point_zup_m=impact.tolist(),
                                              penetration_depth_m=float(collision.penetration_depth))
                    return
                last_stamp = stamp
            time.sleep(1 / self.cfg.control_hz)
        raise RuntimeError('未确认无人机在起飞点静止接地。')

    def _begin_run(self):
        self.tracking_fault = None
        self._speed_phase = "takeoff"
        self._speed_fault = None
        self._phase_motion = {stage: [] for stage in ("takeoff", "preparation", "landing")}
        super()._begin_run()
        self._start_yaw_target = None
        if self.config["preparation"].get("align_start_heading"):
            self._start_yaw_target = start_tangent_yaw(self.live_curve)
        self._holding_start_heading = self._start_yaw_target is not None
        (self._run_dir / 'vehicle_geometry.json').write_text(
            json.dumps(self._collision_receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        (self._run_dir / 'field_frame.json').write_text(json.dumps(dict(
            ground_origin_global_ned_m=self.ground_origin_global_ned.tolist(),
            ground_origin_local_zup_m=self._local_ground_origin_zup.tolist(),
            launch_zup_m=self.rules['launch'], reference_start_zup_m=self.rules['start'],
            ground_start=self._ground_start,
        ), indent=2), encoding='utf-8')

    def _takeoff_goal(self, height):
        x, y, _ = self.rules["launch"]
        return np.array([x, y, height])

    def _rise(self, height):
        super()._rise(height, yaw_target=self._start_yaw_target)

    def _settle(self, *args, **kwargs):
        self._speed_phase = "preparation"
        return super()._settle(*args, **kwargs)

    def _land(self):
        self._speed_phase = "landing"
        owned = self._flight_owned
        try:
            return super()._land()
        finally:
            if owned and self._run_dir and hasattr(self, "_phase_motion"):
                (self._run_dir / "phase_motion.json").write_text(
                    json.dumps(self._phase_motion), encoding="utf-8")

    def _read_state(self):
        state = super()._read_state()
        if self._flight_owned and not self._active:
            self._record_phase_motion(*state[:3])
            self._check_phase_speed(state[1])
        return state

    def _record_phase_motion(self, position, velocity, yaw):
        """Reuse the current AirSim state. No extra RPC or disk I/O during control."""
        kin = self._last_state.kinematics_estimated
        q, w = kin.orientation, kin.angular_velocity
        quat = [q.x_val, q.y_val, q.z_val, q.w_val]
        try:
            tilt = total_tilt_deg(quat)
        except ValueError:
            tilt = None
        self._phase_motion[self._speed_phase].append(dict(
            sim_timestamp_ns=int(self._last_state.timestamp), position_zup_m=position.tolist(),
            velocity_zup_mps=velocity.tolist(), yaw_rad=float(yaw), orientation_ned_xyzw=quat,
            tilt_deg=tilt, acceleration_zup_mps2=from_ned(kin.linear_acceleration).tolist(),
            angular_velocity_body=[w.x_val, w.y_val, w.z_val]))

    def _check_phase_speed(self, velocity):
        speed = float(np.linalg.norm(velocity))
        if speed <= SPEED_LIMIT_MPS or self._speed_fault is not None:
            return
        self._speed_fault = dict(stage=self._speed_phase, speed_mps=speed,
                                 velocity_zup_mps=np.asarray(velocity).tolist(),
                                 sim_timestamp_ns=int(self._last_state.timestamp))
        reason = f"{self._speed_phase} 实测速度 {speed:.6f} m/s 超过 {SPEED_LIMIT_MPS:.2f} m/s"
        self._failure = "；".join(filter(None, (self._failure, reason)))
        try:
            (self._run_dir / "speed_fault.json").write_text(
                json.dumps(self._speed_fault, indent=2), encoding="utf-8")
        except OSError as error:
            self._failure += f"；故障帧写入失败 {error}"
        # During descent, preserve the failure but never interrupt safe landing.
        if self._speed_phase != "landing":
            raise RuntimeError(reason)

    def _validate_speed_policy(self, plan):
        if (not valid_speed_policy(self.rules) or plan["route"]["small_field"] != self.rules
                or self.cfg.max_speed != self.rules["command_limits"]["max_speed_mps"]):
            raise ValueError("实测限速协议不匹配，请按当前条件重新生成参考。")

    def _decode_reference(self, plan, factor):
        self._validate_speed_policy(plan)
        curve = super()._decode_reference(plan, factor)
        checks = reference_checks(curve)
        if not checks["passed"]:
            raise ValueError("冻结参考超出速度、加速度、边界或终速要求")
        return curve

    def _tracking_command(self, p, v, q, qv, qa, observed, sample):
        gains = self.config.get("geometric_tracking")
        if not gains or self.mode != "airsim":
            return super()._tracking_command(p, v, q, qv, qa, observed, sample)
        reference = dict(p=p, v=np.zeros(3), a=np.zeros(3)) if self._paused else dict(p=q, v=qv, a=qa)
        result = track_zup(p, v, sample["orientation_ned_xyzw"], reference, self.live_yaw, gains)
        future = self._client.moveByRollPitchYawThrottleAsync(
            *result["rpc_roll_pitch_yaw_throttle"], self.config["airsim"]["command_duration"],
            vehicle_name=self.vehicle_name,
        )
        self._watch_command(future)
        return {"geometric": result}

    def _desired_heading(self, p, reference_velocity):
        if self._holding_start_heading:
            if hypot(*reference_velocity[:2]) <= .2:
                return self._start_yaw_target
            self._holding_start_heading = False
        return super()._desired_heading(p, reference_velocity)

    def _tracking_sample(self, p, v, yaw, stamp, observed):
        orientation = self._last_state.kinematics_estimated.orientation
        quaternion = [orientation.x_val, orientation.y_val, orientation.z_val, orientation.w_val]
        why = None
        speed = float(np.linalg.norm(v))
        if self.live_previous_stamp is not None and observed == 0 and speed <= SPEED_LIMIT_MPS:
            return None
        if observed < 0 or observed > self.rules["max_sample_gap_s"] + 1e-9:
            why = f"实测状态采样间隔异常 {observed:.6f} s"
        if not inside_field(p, self.rules):
            lower, upper = self.rules["bounds_zup_m"]
            why = f"实测位置 {p.tolist()} m 超出实验区 {lower} 至 {upper} m"
        if self.live_previous_stamp is None:
            limits = self.rules["preparation"]
            preparation_gap = (stamp - self.preparation_rows[-1]["sim_timestamp_ns"]) * 1e-9
            yaw_error = abs(wrap_angle(yaw - (self._start_yaw_target or 0.)))
            if (np.linalg.norm(p - self.rules["start"]) > limits["position_m"]
                    or np.linalg.norm(v) > limits["speed_mps"] or yaw_error > limits["yaw_rad"]):
                why = "参考起始样本未达到位置、速度和偏航准备容差"
            if not 0. <= preparation_gap <= self.rules["max_sample_gap_s"]:
                why = f"准备结束到参考起始的实测采样间隔异常 {preparation_gap:.6f} s"
                observed = preparation_gap
        try:
            tilt = total_tilt_deg(quaternion)
        except ValueError as exc:
            why = str(exc)
            quaternion = None
            tilt = None
        if tilt is not None and tilt > self.rules["max_tilt_deg"]:
            why = f"实测机体总倾角 {tilt:.3f}° 超限"
        if not speed <= SPEED_LIMIT_MPS:
            why = f"实测速度 {speed:.6f} m/s 超过 {SPEED_LIMIT_MPS:.2f} m/s"
        if why:
            self.tracking_fault = dict(reason=why, sim_timestamp_ns=stamp, sample_gap_s=observed,
                                       position_zup_m=p.tolist(), velocity_zup_mps=v.tolist(), yaw_rad=yaw,
                                       orientation_ned_xyzw=quaternion, tilt_deg=tilt)
            (self._run_dir / "tracking_fault.json").write_text(
                json.dumps(self.tracking_fault, ensure_ascii=False, indent=2), encoding="utf-8")
            raise RuntimeError(why)
        return dict(orientation_ned_xyzw=quaternion, tilt_deg=tilt)

    def _advance_targets(self, t, p, v):
        points = self.live_curve.spec["waypoints"]
        if self.route_index >= len(points) - 1:
            return
        orientation = self.live_states[-1]["orientation_ned_xyzw"]
        distance = target_distance(p, points[self.route_index], self.rules, orientation)
        hit = distance <= self.rules["waypoint_radius_m"]
        minimum_speed = self.rules.get("minimum_pass_speed_mps")
        if self.live_curve.spec["policy"] == "pass" and minimum_speed is not None:
            hit = hit and np.linalg.norm(v) >= minimum_speed
        if hit:
            self.route_index += 1
            self._publish(targets=self._target_queue(), hits=self.route_index)
            self._markers(True)
        self._publish(route_markers=self.display_milestones.update(
            t, p, self.route_index, self.live_curve.waypoint_times,
            confirmed_waypoint_distance_m=float(distance) if hit else None))

    def _finish_tracking(self, t, duration, p, v):
        hold_s = self.rules.get("terminal_hold_s")
        if hold_s is None:
            elapsed = (self.live_states[-1]["sim_timestamp_ns"] - self.live_states[0]["sim_timestamp_ns"]) * 1e-9
            if elapsed < duration:
                return
        elif t + 1e-9 < duration + hold_s:
            return
        timeout = self.rules.get("terminal_timeout_s")
        if timeout is not None and t + 1e-9 < duration + timeout:
            # Only the samples around and after reference end are needed on each control tick.
            first_stamp = self.live_states[0]["sim_timestamp_ns"]
            index = bisect_left(self.live_states, first_stamp + ceil(duration * 1e9),
                                key=itemgetter("sim_timestamp_ns"))
            samples = self.live_states[max(0, index - 2):]
            stamps = np.asarray([sample["sim_timestamp_ns"] for sample in samples], dtype=np.int64)
            hold = terminal_hold((stamps - first_stamp) * 1e-9,
                                 np.asarray([sample["position_zup_m"] for sample in samples]),
                                 np.asarray([sample["velocity_zup_mps"] for sample in samples]),
                                 self.live_curve.spec["waypoints"][-1], duration, self.rules,
                                 np.asarray([sample["orientation_ned_xyzw"] for sample in samples]))
            if not hold["passed"]:
                return
        metrics = self._compute_metrics(None)
        if not metrics["control_error_gates_passed"]:
            labels = dict(waypoints="有序航点", terminal_hold="终点距离或速度" if hold_s is None else "终点连续停稳", tilt="总倾角",
                          spatial_bounds="空间边界", sample_clock="采样时钟", measured_speed="实测三维速度")
            if timeout is not None:
                labels["terminal_hold"] += f"（{timeout:g} s 超时）"
            failed = [labels[key] for key, ok in metrics["acceptance_checks"].items() if not ok]
            self._failure = "未通过" + "、".join(failed)
            self._stop("FAILED")
            return
        self._publish(route_markers=self.display_milestones.update(
            t, p, self.route_index, self.live_curve.waypoint_times, goal_reached=True))
        self._complete_tracking()

    def _completion_hits(self):
        return len(self.live_curve.spec["waypoints"])

    def _compute_metrics(self, config):
        if not self.live_states:
            raise ValueError("暂无参考执行采样")
        return flight_metrics(self.live_states, self.live_curve, self.tracking_fault)
