# G4 正式实验收尾报告

生成方式：读取并复核 `reports/g4_formal_20261223/` 的冻结设计、执行账本和派生表。没有新增 AirSim 飞行。

## 结论

- 正式实验审计通过，`accuracy=true`、`time=true`、`success=true`。
- 30 条航线，360 个逻辑实验项，271 次独立飞行日志，75 个逻辑项复用已执行的相同轨迹。
- G2→AB 等时 P95 中位降幅为 16.74%，配对数 n=27。
- G2→pace 同质量停稳确认时间中位提前 408.0 ms，配对数 n=11。
- 以上是两条分开的主结论，不能合并成每条轨迹同时取得精度和停稳收益。

## 分母与执行状态

- 共同几何预检拒绝 1 条航线，折算为 12 个逻辑项。
- 场地预检拒绝来自 2 条航线，共 17 个逻辑项。
- 实际飞行表包含 271 次尝试，运行时失败数为 0。预检拒绝不计为飞行失败，但保留在 360 项分母内。
- 详表见 `denominator.csv` 和 `arm_counts.csv`。

## 三类指标分开汇报

- 精度：G2→AB 等时 P95 中位降幅 16.74%，确认时间变化 1.53%。
- 停稳：G2→pace 同质量中位提前 408.0 ms，确认时间相对增益 3.46%。
- 规划：29 条可规划航线的规划墙钟中位数 71.56 s，范围 57.54–77.81 s。该字段包含本批离线规划与验证，不是在线端到端延迟。
- 分离表见 `metric_separation.csv`。

## C 稳定性复核

从已有正式记录选择 5 条航线，覆盖 3、4、5 个中间点，以及等时 ABC 独立候选、pace 末段制动候选和 C 回退。没有重复飞行。

| 航线 | 模式 | C 是否改变前序轨迹 | 结果 | 解释 |
|---|---|---:|---|---|
| final-3via-01 | speed_pace | 是 | passed / formal | changed speed candidate; direct pre-C flight not scheduled |
| final-4via-03 | equal_time_abc | 是 | passed / formal | independent equal-time C trajectory |
| final-4via-05 | speed_pace | 是 | passed / formal | changed speed candidate; direct pre-C flight not scheduled |
| final-5via-06 | speed_pace | 是 | passed / formal | changed speed candidate; direct pre-C flight not scheduled |
| final-5via-08 | speed_pace | 否 | passed / reused_abc | C fallback, no independent C trajectory |

C 复核只说明候选生成、回退和已有飞行回执的一致性。pace 的直接前序 `pace_before_c` 没有作为独立飞行臂排入正式批次，因此不能从这 5 条记录单独估计 C 的实测因果收益。等时 ABC 中绝大多数航线回退到 AB，只有 `final-4via-03` 保留了独立 C 轨迹。详表见 `c_stability.csv`。

## G5 现状

仓库中没有找到 G5 的算法定义、目标函数、约束公式、参数范围或验收门槛。现有文档和源码只定义到 G4，不能据此写出一个所谓的 G5 公式。G5 暂不启动，待先形成经过确认的数学定义和预注册方案。

## 限制

- 结论只适用于本次冻结仿真条件。不能外推到实机、任意航线或统计显著性。
- 日志中的 CasADi `NaN detected` 是求解器尝试警告，最终参考、飞行回执和独立审计仍通过。它应作为后续规划器稳健性问题保留。
- 不重新打开 `capture_overview`，没有相机输入，也没有视觉闭环。

机器可读冻结清单见 `freeze_manifest.json`。
