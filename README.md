# AirSim 轨迹实验

双击「打开轨迹实验面板.cmd」进入 8 × 8 × 2.5 m 的实验场地。在 Qt5 面板选择一组实验和一种参考轨迹即可预览。连接 AirSim 后，点击「开始所选飞行」执行该组合。

无人机的 UE 外观与居中的碰撞盒尺寸均为 **30 × 30 × 16.4 cm**。无人机从场地中心 (4, 4, 0) m 起飞，到达参考起点 S 并对准轨迹的起始水平切线。位置、速度及偏航收敛后开始跟踪计时，准备时间单独记录。

## 基线与实验

| 方法 | 参考轨迹 |
|---|---|
| 五次 B 样条 | 插值全部航点。以折线在 Greville 节点的采样值作为控制点拟合目标 |
| MinSnap | 七次分段多项式，约束到 jerk 连续并最小化全程积分平方 snap |
| 三维 C² 五次 PH 样条 | 由 C¹ 二次四元数 B 样条构造 PH 速度，再积分得到五次位置曲线 |
| 五次 B 样条 MinSnap | 共用五次 B 样条节点与插值条件，优化控制点以最小化全程积分平方 snap |

面板默认列出 30 条随机航线，分别包含 3、4、5 个中间航点。[30 条航线的坐标](configs/small_field_routes.json)

三组早期实验使用 NumPy PCG64 种子 `20261211`，在 X/Y ∈ [1, 7] m、Z ∈ [0.5, 2] m 内均匀采样四点并保留到毫米。冻结坐标来自第 2、3、5 次抽样，点间距均至少 1 m。当前四种基线在这三组坐标上均通过场内预检。[早期实验坐标](configs/baseline_experiments.json)

每组四种参考共用同一套航点时刻，起终点参考速度与加速度均为零。先由航段距离和参考限幅确定相对时长，再根据四条曲线的连续时间速度和加速度峰值统一调整时长。

- **实验验收**统一使用三维参考速度 ≤ 1.60 m/s、三维参考加速度 ≤ 1.50 m/s²、实测总倾角 ≤ 20°。中间点按顺序检查实测三维距离 ≤ 0.30 m。终点用参考结束时或之后的第一帧实测状态，要求三维距离 ≤ 0.25 m 且速度 ≤ 0.50 m/s。距离从机体参考点计算。关闭 AirSim 相机截图和自动录制。[小场地配置](configs/small_field.json)

## TOPPQuad 计时

选好路线和参考轨迹后，将「基线计时」切换为「TOPPQuad」。连接 AirSim，点击「计算 TOPPQuad」。计算完成后，面板显示求解参考时长、执行参考时长和规划耗时。点击「开始所选飞行」后由几何控制器跟踪。

四种轨迹均支持重计时，路径和航点坐标沿用所选基线。求解使用 AirSim 核验的 GenericQuadX 名义动力参数和上游 100 节点求解器。求解时使用配置的参考速度上限，并在每个区间的两端施加配置的三维参考加速度上限。导出复核连续时间峰值，若节点间仍有超限，按实际峰值拉长执行时钟。求解约束、时间解、推力解、时间倍率和导出预检保存在飞行清单的 `plan.toppquad`。

若在新工作区尚未安装求解器，运行以下命令。程序从本地 Git 对象读取固定提交的求解器。

```powershell
git clone https://github.com/maokat12/lbTOPPQuad.git .runtime/toppquad_upstream
git -C .runtime/toppquad_upstream checkout --detach 3db181cb0c76baaa1669f859f16a83060c2ee7a0
.\.venv\python.exe -m pip install --target .runtime/toppquad_deps --no-deps casadi==3.7.2
```

## G4 联合调速研究

[2026 年 12 月 18 日实验总结、配对数据与复核方法](reports/g4_joint_20261218/结果.md)涵盖固定 PH 路径的接缝约束、弯道调速与终端制动。首轮新航线中，G4 相对 G2 的正交误差 P95 降低 12.40%，确认停稳晚 618 ms。研究入口独立于日常 Qt5 面板。

## 遥测与回放

面板显示参考与实测轨迹。飞行时显示参考跟踪时刻、实测速度、加速度和三维位置误差。`states.csv` 与 `live_states.jsonl` 保留逐帧数值，`summary.json` 保存位置误差 RMSE、峰值和验收结果。参考系数、航点时刻和运行条件保存在 `live_manifest.json`。

在「本项目飞行记录」中选择记录即可回放或打开数据目录。使用「显示 UE 场景」查看仿真地图。

下载仓库后可在浏览器打开 30 条航线的离线结果页，查看逐条配对、跟踪时间和三维回放。该批次使用取消相邻节点推力差上限后的 TOPPQuad，在启用起步航向对准前完成。[30 条航线结果页](outputs/small_field_30_routes_no_thrust_step_20261214/index.html)

每次飞行的 `vehicle_geometry.json` 保存尺寸、碰撞资产哈希和 UE 读回的机体根组件。飞行动力采用 SimpleFlight / GenericQuadX 的 1 kg、推重比 2.5 配置。原始遥测和落地回执在 `logs/`，冻结规划与批次审计在 `reports/`。

## 历史归档

旧 S 型、U 型回转和三维拱形预设及 27 架次结果移至 `D:/foraisimTOPPQuad_experiment_archive_20261202_center_start`。该目录的 `manifest.json` 保存原始路径，供恢复报告中的链接。

## 本机检查

```powershell
.\打开轨迹实验面板.cmd --check
```

该命令离屏检查面板。本机复用 `.venv`、已编译的 AirSim Blocks 和 UE 4.27。主控依赖见 `requirements.txt`，AirSim 本地修改见[补丁说明](patches/README.md)。
