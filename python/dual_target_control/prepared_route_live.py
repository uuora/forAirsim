"""Route preview and measured start preparation for a supplied reference."""
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .runtime import ControlRuntime,wrap_angle
from .route_live import RouteLiveRuntime
from .route_curve import decode_route
from .simulator import ROOT
from velocity_command import limit_command
from .route_milestones import RouteMilestones


class PreparedRouteRuntime(RouteLiveRuntime):
    protocol_revision=15
    additional_source_paths = RouteLiveRuntime.additional_source_paths + [
        Path(__file__), Path(__file__).with_name('route_milestones.py'),
    ]

    def __init__(self,config,mode='airsim'):
        self.preparation_events=[];self.preparation_rows=[];self._hold_previous=np.zeros(3)
        self.display_milestones=RouteMilestones(self._task(config))
        super().__init__(config,mode)

    def _task(self, config=None):
        config = self.config if config is None else config
        task = config['preparation']['task']
        return dict(start=task['start'], waypoints=task['points'], policy_name='连续过点',
                    small_field=config['small_field'], waypoint_radius_m=config['small_field']['waypoint_radius_m'],
                    baseline_experiment_id=config['curve_experiment'].get('baseline_experiment_id'))
    def _curve(self):return self.live_curve or SimpleNamespace(spec=self._task())

    def _preview(self):
        self.route_index=0;self.live_curve=None
        plan = self.config['curve_experiment'].get('plan')
        self.preview_curve = decode_route(plan) if plan else None
        path = []
        if self.preview_curve is not None:
            path = self.preview_curve.sample(np.linspace(0, self.preview_curve.duration_s, 240)).tolist()
        self.display_milestones=RouteMilestones(self._task())
        connected = self.snapshot()['connected']
        if self.mode=='airsim' and connected:
            state=self._client.getMultirotorState(vehicle_name=self.vehicle_name)
            local=state.kinematics_estimated.position;world=self._client.simGetObjectPose(self.vehicle_name).position
            point = self._position_zup(local)
            self.marker_origin = np.array([world.x_val, world.y_val, world.z_val]) - point * [1, 1, -1]
            self._markers(True)
        self._publish('READY' if connected else 'IDLE', planned_path=path,trail=[],targets=self._target_queue(),preparation_point=self._task()['start'],route_markers=self.display_milestones.markers,
            marker_world_origin_ned=self.marker_origin.tolist(),route_policy=self._task()['policy_name'],
            message='航点已更新。')

    def _event(self,stage,**values):
        self.preparation_events.append(dict(stage=stage,host_monotonic_s=time.perf_counter(),utc_ns=time.time_ns(),**values))
        if 'small_field' in self.config and stage in ('SETTLING_ARRIVED','REFERENCE_STARTED'):
            return
        self._write_preparation()

    def _write_preparation(self):
        (self._run_dir/'preparation.json').write_text(json.dumps(dict(events=self.preparation_events,
            samples=self.preparation_rows,scope='Preparation excluded from reference tracking time'),ensure_ascii=False,indent=2),encoding='utf-8')

    def _begin_run(self):
        self.preparation_events = []
        self.preparation_rows = []
        self._hold_previous = np.zeros(3)
        self.display_milestones = RouteMilestones(self._task())
        super()._begin_run()
        if self.config['curve_experiment'].get('baseline_experiment_id'):
            self._event('REFERENCE_READY', source='preplanned_baseline')

    def _validate_reference_start(self,p0):
        if not np.allclose(p0,self._task()['start'],atol=1e-9):raise ValueError('规划起点与准备点不一致')

    def _hold_tick(self,goal,stage,previous,yaw_target):
        if self._stop_requested.is_set():raise RuntimeError('用户取消准备/规划；本次保留为中止记录')
        tick=time.perf_counter();p,v,yaw,_=self._read_state();dt=max(.005,min(.1,tick-previous))
        self._check_initial_position(p)
        raw=1.5*(goal-p)-.8*v
        cap = min(2., self.cfg.max_speed) if 'small_field' in self.config else 2.
        limited=limit_command(raw,self._hold_previous,dt,cap,self.cfg.max_acceleration)
        self._hold_previous=np.array(limited['limited']);self._send(self._hold_previous,math.degrees(yaw_target))
        errors=[float(np.linalg.norm(goal-p)),float(np.linalg.norm(v)),abs(wrap_angle(yaw-yaw_target))]
        self.preparation_rows.append(dict(host_monotonic_s=tick,stage=stage,position=p.tolist(),velocity=v.tolist(),
            yaw_rad=yaw,errors=errors,command=self._hold_previous.tolist()))
        self._publish(position=p.tolist(),velocity=v.tolist(),yaw=yaw,preparation_point=goal.tolist(),
            preparation_error_m=errors[0],planned_path=[])
        time.sleep(max(0.,1/self.cfg.control_hz-(time.perf_counter()-tick)))
        return tick,errors

    def _settle(self,goal,stage,timeout,*,yaw_target=None):
        tolerances = self.config.get('small_field', {}).get('preparation', dict(
            position_m=.02, speed_mps=.03, yaw_rad=.03, samples=5))
        if yaw_target is None:
            yaw_target = 0.
            self._publish(stage,'到准备点并收敛位置、速度与朝向。',running=True)
        else:
            self._event(stage+'_STARTED', target_yaw_rad=yaw_target)
            self._publish(stage,'到准备点并对准参考轨迹的起始方向。',running=True)
        begin=previous=time.perf_counter();settled=0
        last_stamp = None
        while time.perf_counter()-begin<timeout:
            previous,errors=self._hold_tick(goal,stage,previous,yaw_target)
            if 'small_field' in self.config:
                stamp = int(self._last_state.timestamp)
                self.preparation_rows[-1]['sim_timestamp_ns'] = stamp
                self.preparation_rows[-1]['new_state'] = last_stamp != stamp
                if last_stamp == stamp:
                    continue
                if last_stamp is not None and not 0 < (stamp-last_stamp)*1e-9 <= self.config['small_field']['max_sample_gap_s']:
                    settled = 0
                last_stamp = stamp
            limits = [tolerances['position_m'], tolerances['speed_mps'], tolerances['yaw_rad']]
            settled=settled+1 if all(value <= limit for value, limit in zip(errors, limits)) else 0
            if settled>=tolerances['samples']:
                self._event(stage+'_ARRIVED',position=self.snapshot()['position'],velocity=self.snapshot()['velocity'],
                    tolerances=dict(position_m=limits[0],velocity_mps=limits[1],yaw_rad=limits[2]));return
        raise TimeoutError('未在规定时间内收敛到准备点')

    def _rise(self, height, *, yaw_target=None):
        ControlRuntime._rise(self, height)
        self._settle(np.asarray(self._task()['start']), 'SETTLING', 10., yaw_target=yaw_target)

    def _start(self):
        if not self.config.get('curve_experiment', {}).get('plan'):
            raise RuntimeError('请先接入参考轨迹。')
        super()._start()
        if self._active:
            self._event('REFERENCE_STARTED')

    def _save(self, outcome):
        super()._save(outcome)
        if self._run_dir and self._summary_written:
            self._write_preparation()
            (self._run_dir / 'route_display.json').write_text(json.dumps(
                dict(markers=self.display_milestones.markers, events=self.display_milestones.events),
                ensure_ascii=False, indent=2), encoding='utf-8')

    def _advance_targets(self,t,p,v):
        super()._advance_targets(t,p,v)
        markers=self.display_milestones.update(t,p,self.route_index,self.live_curve.waypoint_times,self.live_marker_hidden)
        self._publish(route_markers=markers)

    def _markers(self,visible):
        if not self._active:return super()._markers(visible)
        if self.mode!='airsim':return
        points=self._target_queue() if visible else []
        key=(tuple(tuple(p) for p in points),tuple(self.marker_origin))
        if key==self.marker_cache:return
        if self._scene is None:
            from .native_scene import NativeScene
            self._scene=NativeScene(self.config,self)
        self._scene.sync_targets(dict(points=points,origin=self.marker_origin.tolist(),route_index=self.route_index,
            reference_time_s=self.live_elapsed,run_dir=str(self._run_dir)))
        self.marker_cache=key
        self._publish(marker_status='显示线程正在更新红/蓝目标；控制不等待显示RPC。',route_index=self.route_index,
            route_total=len(self._curve().spec['waypoints']))

    def _accept_target_receipts(self,payload,receipts):
        if payload['run_dir']!=str(self._run_dir):return
        self.live_marker_receipts.extend(receipts)
        self._publish(marker_status='红/蓝目标已由独立观察线程更新并读回。')

    def _handle(self,command,value):
        # Reuse the observer on the same connection. A task edit must not hide,
        # recreate and re-centre the camera before every flight.
        keys=('host','port','vehicle','project','map')
        same=command=='configure' and all(self.config.get('airsim',{}).get(k)==value.get('airsim',{}).get(k) for k in keys)
        if same and self._scene is not None and not self._active and not self._flight_owned:
            scene=self._scene;self._scene=None
            self._publish('CONFIGURING','正在应用任务，保留当前UE视角。',execution_id=value.get('curve_experiment',{}).get('execution_id'))
            try:ControlRuntime._handle(self,command,value)
            finally:self._scene=scene
            scene.update_config(self.config);self._preview()
            if self.snapshot().get('connected') and self.config['curve_experiment'].get('auto_show_scene'):self.show_scene()
            return
        super()._handle(command,value)
