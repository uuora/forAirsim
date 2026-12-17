# TOPPQuad G4 联合改进方案与数学模型

**固定三维路径下的闭环误差预测、过点速度约束与终端制动**

2026 年 12 月 16 日 · SmallField · 第三章研究设计

**三个改进共用一条时间律，组成一个 G4 算法。** 路径和控制器固定后，规划器要决定沿途各处走多快。接缝判据筛选允许的过点速度，闭环预测决定时间分给哪一段，末段制动把终点停稳纳入优化。开发时逐项验证，最终用同一条轨迹执行。

| 模块 | 回答的问题 | 参与优化的方式 |
|---|---|---|
| A　接缝与过点速度 | 哪些速度会使机体在拼接点需要突然改变倾转角速度？ | 给出局部候选速度集合，复核最终时间律的左右极限 |
| B　闭环误差与时间分配 | 同样多的时间，分给哪一段最能减小偏差？ | 用响应模型预测误差，依据局部敏感度调整时间律 |
| C　终端制动 | 从哪里开始减速，能更早到达并保持低速？ | 移动末段制动起点，比较预测停稳确认时间 |

**研究状态。** A 已有局部推导与离线反例。B 的响应参数和误差余量仍需辨识。C 已有独立停稳观测记录。完整 G4 的性能、计算开销和相对已有方法的创新性均待验证。[^local1][^local2]

## 1　为什么要改变优化目标

在启用起步航向对准之前，项目对 30 条航线、4 种几何、2 种计时安排了 240 项实验。其中 210 项通过，16 项参考预检拒绝，14 项飞行未通过。以下仅统计两种计时均通过的 100 对，差值取 TOPPQuad 减普通计时。[逐次实验](../../outputs/small_field_30_routes_no_thrust_step_20261214/逐次实验.csv) · [配对明细](../../outputs/small_field_30_routes_no_thrust_step_20261214/配对对比.csv)

| 配对指标 | 差值中位数 |
|---|---:|
| 实测跟踪时间 | −3.377 s |
| 位置误差均方根 RMSE | +0.0599 m |
| 规划墙钟时间 | +14.251 s |
| 规划时间与跟踪时间之和 | +9.944 s |

最后一行先逐对求和再取中位数，混合了主机时间与仿真时间，只能用于估算开销。新实验应使用同一主机时钟记录从规划请求到收到停稳确认样本的总耗时。旧记录的观察窗口不足以追认连续停稳。[^local3]

假如同一模型下的最短参考时间已经达到全局最优，增加约束只能保持或提高这个最优值。G4 因而分两步检验收益。

1. **固定参考时间，比较跟踪误差。** 验证把时间从余量充足的区段转给困难区段是否有效。
2. **固定误差与成功率要求，比较实际停稳时间。** 验证提前制动等调整能否减少过冲和后续修正。

## 2　共同基础与 G3 基线

### 2.1　路径、时间律与运动学

设固定路径为 $\mathbf p(s)=[x(s),y(s),z(s)]^\top$，$s\in[0,S]$。项目以基础曲线的时间作为路径参数，$s$ 不必等于弧长。用单调映射 $s(t)$ 生成参考轨迹 $\mathbf p_r(t)=\mathbf p(s(t))$。撇号表示对 $s$ 求导，点表示对执行时间 $t$ 求导。

$$
h(s)=\dot s^2,\qquad
\dot s=\sqrt h,\qquad
\ddot s=\frac12h',\qquad
\dddot s=\frac12\sqrt h\,h''.
$$

在正速的光滑区间内应用链式法则，得到

$$
\begin{aligned}
\mathbf v_r &= \mathbf p'\sqrt h,\\
\mathbf a_r &= \mathbf p''h+\tfrac12\mathbf p'h',\\
\mathbf j_r &= \sqrt h\left(\mathbf p'''h+
\tfrac32\mathbf p''h'+\tfrac12\mathbf p'h''\right).
\end{aligned}
$$

实际参考速率为 $\|\mathbf p'\|\sqrt h$。调整 $h$ 会同时改变通过速度、加减速过程和加加速度（jerk）。起止悬停、切线退化和拼接点需要单独检查。若路径端点的 $\mathbf p'=0$，即使 $h$ 非零，参考物理速度也可以为零。

### 2.2　原目标与动力学

总参考时间为

$$
T[h]=\int_0^S\frac{ds}{\sqrt{h(s)}}.
$$

G3 在相邻节点之间使用分段线性 $h$。对应的区间时间与作者代码中的目标函数为

$$
\begin{aligned}
\Delta t_i &= \frac{2\Delta s_i}{\sqrt{h_i}+\sqrt{h_{i+1}}},\\
J_{\mathrm{G3}} &= \sum_{i=0}^{N-2}\Delta t_i+
10^{-4}\sum_{i=0}^{N-2}
\left\|\frac{\mathbf w_{i+1}-\mathbf w_i}{\Delta s_i}\right\|^2.
\end{aligned}
$$

$\mathbf w_i$ 为相位域角速度变量。采用更高阶时间律后，应根据最终导出的时间映射复算时长。[TOPPQuad 原论文，式（13）至（23）](https://arxiv.org/pdf/2309.11637#page=3) · [作者固定版本的目标与约束](https://github.com/maokat12/lbTOPPQuad/blob/3db181cb0c76baaa1669f859f16a83060c2ee7a0/TOPPQuad/TQ_trajectory.py#L163-L244)

在高度向上的惯性坐标系取 $\mathbf G=(0,0,g)^\top$，令 $R$ 为机体到惯性系的旋转矩阵，$f$ 为总推力，$J$ 为转动惯量，$\boldsymbol\omega$ 为物理机体角速度。无阻力刚体关系为

$$
\begin{aligned}
m(\mathbf a_r+\mathbf G)&=fR\mathbf e_3,\\
J\dot{\boldsymbol\omega}
+\boldsymbol\omega\times(J\boldsymbol\omega)&=\boldsymbol\tau.
\end{aligned}
$$

**实现边界。** 上式解释物理关系。作者提交 `3db181c` 的旋转离散式与原论文式（21）存在差异。G3 固定使用该提交的旋转方程和端点条件、100 个节点及单桨推力上下界。SmallField 适配继续移除相邻节点单桨推力差 0.01 N 限制。G4 从同一基线出发，另行检查最终导出参考。替换力矩公式的结果单列为诊断。[项目求解器](../../python/trajectory_research/toppquad.py) · [基线决定](../../AGENTS.md)

各组共用三维参考速度上限 1.60 m/s、参考加速度上限 1.50 m/s²、实测总倾角上限 20°、50 Hz 控制频率和 0.10 s 采样间隔保护。参考上限与实测峰值分别报告。机体、地图、航点、几何控制器和起步对准规则保持一致。[场地配置](../../configs/small_field.json) · [项目说明](../../README.md)

## 3　模块 A　从推力方向变化率筛选过点速度

### 3.1　先区分两类接缝

时间律的斜率跳变会使参考加速度突变。原几何即使位置、速度和加速度连续，三阶导数也可能在拼接处发生跳变。前者应先通过时间律平滑与单侧检查处理，后者需要分析通过速度和局部高阶时间导数。[^local4]

忽略阻力和外扰，定义质量归一化推力 $\mathbf F$、推力单位方向 $\mathbf n$ 和正交投影矩阵 $P$。当 $\|\mathbf F\|>0$ 时，

$$
\mathbf F=\mathbf a_r+\mathbf G,\qquad
\mathbf n=\frac{\mathbf F}{\|\mathbf F\|},\qquad
P=I-\mathbf n\mathbf n^\top.
$$

对单位向量求导，得到

$$
\dot{\mathbf n}=\frac{P\mathbf j_r}{\|\mathbf F\|}.
$$

这说明垂直于推力方向的 jerk 决定倾转运动的两个分量。绕推力轴的转动需要另查偏航，完整运动还要核验力矩与单桨推力。[Mueller、Hehn 与 D’Andrea，式（9）至（12）](https://hiperlab.berkeley.edu/wp-content/uploads/2018/05/2015_AComputationallyEfficientMotionPrimitiveForQuadrocopterTrajectoryGeneration.pdf#page=4)

### 3.2　局部最小跳变

设内部拼接点两侧的 $\mathbf p,\mathbf p',\mathbf p''$ 连续，$\mathbf u=\mathbf p'\ne0$。假设 $r=\dot s>0$ 和 $b=\ddot s$ 连续，允许三阶时间导数有差值。以右极限减左极限定义

$$
\mathbf D=\mathbf p'''_+-\mathbf p'''_-,
\qquad c=\dddot s_+-\dddot s_-.
$$

由链式法则，

$$
\Delta\mathbf j=r^3\mathbf D+\mathbf u c,\qquad
\Delta\dot{\mathbf n}
=\frac{P(r^3\mathbf D+\mathbf u c)}{\|\mathbf F\|}.
$$

固定 $r,b$，暂时放开相邻区间对 $c$ 的限制，最小化 $\|P(r^3\mathbf D+\mathbf u c)\|^2$。当 $P\mathbf u\ne0$ 时，对 $c$ 求导并令导数为零，

$$
c^*=-r^3\frac{(P\mathbf u)^\top P\mathbf D}{\|P\mathbf u\|^2},
\qquad
R_{\min}(r,b)=
\frac{\|P(r^3\mathbf D+\mathbf u c^*)\|}{\|\mathbf F\|}.
$$

若 $P\mathbf u=0$，改变 $c$ 对投影没有作用。若明确要求时间映射三阶连续，则只能取 $c=0$。因此，$R_{\min}$ 是局部放松得到的下界，只有超出预算时才能据此排除候选。

### 3.3　从局部下界到候选速度集合

令 $\mathcal B_i(r)$ 表示第 $i$ 个接缝在给定进度速率下、满足平移限幅的进度加速度集合。定义

$$
\mathcal V_i=
\left\{\|\mathbf u_i\|r \ \middle|\
r>0,\ \exists b\in\mathcal B_i(r),\
R_{\min,i}(r,b)\leq\varepsilon_\omega\right\}.
$$

严格连续模式取 $\varepsilon_\omega=0$，另设数值误差容限。近似跟踪模式根据独立闭环校准确定允许的跳变。两种模式分别报告。实际时间律仍要逐点核验 $\|\Delta\dot{\mathbf n}_i\|$，不能把局部候选直接当作可执行解。

在非退化情况下，严格连续要求 $\mathbf D$ 落在 $\mathbf u$ 与 $\mathbf F$ 张成的平面内。由 $\mathbf u\times(\mathbf u b)=0$，得到关于 $h=r^2$ 的一次必要条件

$$
\mathbf D^\top(\mathbf u\times\mathbf G)
+h\,\mathbf D^\top(\mathbf u\times\mathbf p'')=0.
$$

在已筛查的 30 条 PH 路径中，120 个内部拼接点有 65 个无正根，54 个正根超过平移限制，仅 1 个保留为局部候选。该结果限定于原几何、非零速过点和严格连续假设，不能由此计算飞行失败率。[^local5][^local6]

**为何要保留多个区间？** 在 random-5via-06 第四个中间点，用事后选取的 0.001 rad/s 作数学示例，候选集合约为 $(0,0.8613]\cup[1.4227,1.5873]$ m/s。改变阈值后，分离现象可能消失。该示例说明降速未必单调减小局部下界，实际工程容差仍待辨识。[^local7]

## 4　模块 B　用闭环误差决定时间分配

### 4.1　把现有控制器纳入预测

令 $\mathbf x,\mathbf v,\mathbf a$ 为飞行器的位置、速度与加速度。定义误差 $\mathbf e_p=\mathbf x-\mathbf p_r$ 和 $\mathbf e_v=\mathbf v-\mathbf v_r$。项目几何外环先计算

$$
\mathbf a_{\rm req}
=\mathbf a_r-K_p\mathbf e_p-K_v\mathbf e_v.
$$

经过限幅、倾角和推力处理得到等效指令 $\mathbf a_{\rm cmd}$。实际系统由 SimpleFlight 执行内环。预测时应重放现有控制逻辑，包括低速航向分支和上一帧航向记忆。[几何外环实现](../../python/dual_target_control/geometric_control.py)[^local8]

首版拟用带延迟的一阶响应近似从指令到实际加速度的过程，

$$
\Lambda\dot{\mathbf a}(t)+\mathbf a(t)
=K_a\mathbf a_{\rm cmd}(t-d)+\mathbf b_a.
$$

$\Lambda=\operatorname{diag}(\tau_x,\tau_y,\tau_z)$ 为正时间常数矩阵，$K_a$ 为响应增益，$d$ 为以秒计的执行延迟，$\mathbf b_a$ 为偏置。先按水平、垂直通道拟合。只有在独立航线上能够预测调时后的误差变化方向，才把模型用于候选选择。[^local3]

### 4.2　为什么 jerk 会影响误差

为看清作用机制，先取单轴、单位增益、零纯延迟、零偏置且未饱和的情形。记 $e=x-p_r$。由

$$
\tau\dot a+a=a_r-K_pe-K_v\dot e,\qquad
a=\ddot e+a_r,\qquad
\dot a=\dddot e+j_r,
$$

得到

$$
\boxed{\tau\dddot e+\ddot e+K_v\dot e+K_pe=-\tau j_r.}
$$

取零初始误差及相应零初始导数，以 $\lambda$ 表示拉普拉斯变量，则

$$
\frac{E(\lambda)}{J_r(\lambda)}
=\frac{-\tau}{\tau\lambda^3+\lambda^2+K_v\lambda+K_p}.
$$

这给出 A 与 B 的联系。时间律改变参考 jerk，响应滞后使 jerk 进入误差方程。相同的 jerk 峰值若持续时间、方向或出现位置不同，误差响应也可能不同。因此 B 需要沿整条轨迹递推。以上推导只适用于简化模型，不能推出完整 AirSim 闭环的稳定性。

### 4.3　离散预测与误差分解

设 $\Delta t_k=t_{k+1}-t_k$，按时间戳插值得到延迟指令。对一步内的延迟输入作零阶保持，并用步初加速度近似积分，

$$
\begin{aligned}
D_k &= \operatorname{diag}\left(\exp(-\Delta t_k/\tau_j)\right),\\
\hat{\mathbf a}_{k+1}
&=D_k\hat{\mathbf a}_k+(I-D_k)
\left[K_a\mathbf a_{\rm cmd}(t_k-d)+\mathbf b_a\right],\\
\hat{\mathbf v}_{k+1}
&=\hat{\mathbf v}_k+\hat{\mathbf a}_k\Delta t_k,\\
\hat{\mathbf x}_{k+1}
&=\hat{\mathbf x}_k+\hat{\mathbf v}_k\Delta t_k+
\tfrac12\hat{\mathbf a}_k\Delta t_k^2.
\end{aligned}
$$

每一步都以预测状态重新计算控制指令，只使用起始状态和规划时已知的参考。令 $\mathbf t=\mathbf p'/\|\mathbf p'\|$ 为路径单位切向量，将位置误差分成沿程与正交分量，

$$
\mathbf e_\parallel=\mathbf t\mathbf t^\top\mathbf e_p,\qquad
\mathbf e_\perp=(I-\mathbf t\mathbf t^\top)\mathbf e_p.
$$

主指标 $E_{\perp,95}$ 取参考速率超过 0.20 m/s 且切线有效时 $\|\mathbf e_\perp\|$ 的第 95 百分位数。另报有效样本覆盖率、全程 RMSE、峰值、航点偏差与终速。低速区间单列位置与速度，避免归一化退化。

### 4.4　时间修正与敏感度

从 G3 解构造经连续性和限幅复核的初始时间律 $\bar h_0$。设 $B_j$ 为局部基函数，初期选 4 至 8 个窗口，末段窗口允许随制动起点 $s_b$ 移动。

$$
h_{\boldsymbol\theta}(s)=\bar h_0(s)+
\sum_{j=1}^{M}\delta_j B_j(s;s_b),\qquad
\boldsymbol\theta=(\delta_1,\ldots,\delta_M,s_b).
$$

基函数需要保证 $h,h'$ 在常规接缝处连续，并按 A 的假设处理 $h''$ 的左右极限。若只在原始分段线性 $h$ 上叠加光滑修正，原来的斜率跳变仍可能保留。平滑后若原时长不可行，记录超限与额外时间。

固定总时长，通过同一补偿规则给第 $i$ 段增减 $\Delta T$，其他有余量的区段反向补偿。用全程预测误差 $E$ 估计

$$
S_i\approx\frac{E_i^{(+)}-E_i^{(-)}}{2\Delta T}.
$$

两侧均可行才使用中心差分。$S_i$ 越负，表示按该补偿规则给这段增加时间，预计越能减小误差。每次更新均需重算真实积分时长与约束。若无余量可供转移，就报告达到目标精度所需的时间代价。

| 示例航段 | 初始分配 | 调整后 | 时间变化 |
|---|---:|---:|---:|
| 起步 | 2.0 s | 2.0 s | 0.0 s |
| 平直段 | 4.0 s | 3.6 s | −0.4 s |
| 急转弯 | 2.0 s | 2.3 s | +0.3 s |
| 出弯段 | 2.0 s | 1.9 s | −0.1 s |
| 终端制动 | 2.0 s | 2.2 s | +0.2 s |
| **合计** | **12.0 s** | **12.0 s** | **0.0 s** |

上表只演示如何在同一时间预算内交换 0.5 s。能否通过动力学检查、是否降低跟踪误差，都需要另行验证。

## 5　模块 C　优化末段制动与停稳确认时间

### 5.1　制动从哪里开始

即使参考终速 $\mathbf v_r(T)=0$，实际终速仍可能为 $\mathbf e_v(T)$。令 $s_b$ 为末段持续减速的起点，$v_b$ 为该点的速率。末段剩余弧长与初始制动距离估计为

$$
L_b=\int_{s_b}^{S}\|\mathbf p'(s)\|\,ds,\qquad
L_{\rm brake}\approx v_b d+\frac{v_b^2}{2a_{\rm brake}}.
$$

估计式假定延迟期间匀速、之后以正的减速度幅值 $a_{\rm brake}$ 匀减速。用它生成制动位置初值，再由模块 B 比较不同 $s_b$ 的全程预测结果。末段还要考虑转弯和升降对可用加速度的占用。

### 5.2　如何定义停稳

原任务要求按顺序进入各中间航点 0.30 m 范围，在参考结束时或之后的第一帧同时满足终点距离不超过 0.25 m、实测速率不超过 0.50 m/s。原判定失败时保留失败。额外观察不能补过原门槛。[原任务配置](../../configs/small_field.json)

从最后一个有序中间航点通过后的下一帧 $t_0$ 开始，定义终点双条件

$$
Q(t)=
\left[\|\mathbf x(t)-\mathbf p_g\|\leq0.25\ {\rm m}\right]
\land
\left[\|\mathbf v(t)\|\leq0.50\ {\rm m/s}\right].
$$

令 $W=0.50$ s。首次达标时刻和停稳确认时刻为

$$
\begin{aligned}
T_{\rm hit}&=\inf\{t\geq t_0\mid Q(t)\},\\
T_{\rm confirm}&=\inf\{t\geq t_0+W\mid
Q(\xi)\ \text{对所有}\ \xi\in[t-W,t]\ \text{成立}\}.
\end{aligned}
$$

按仿真时间戳逐帧判定。首个连续合格区间的起点记为 $T_{\rm set}$，累计满 0.50 s 的首个合格样本记为 $T_{\rm confirm}$。中途越界重新计时。原终点通过后继续观测 3 s，另记确认后是否再次越界，缺少观察窗口的历史记录单列。[^local9]

**为什么还要记录确认后的状态？** 现有 b02 平滑参考先导中，首次达标约为 6.996 s，确认约为 7.503 s，随后曾再次超出双条件。这一条记录证明两个事件需要分别记录，尚不能评价自适应制动的效果。[^local10]

## 6　统一优化模型与求解流程

### 6.1　同一条时间律连接三个模块

内层状态与控制变量为 $\mathbf X=\{h_i,\mathbf q_i,\mathbf w_i,\mathbf f_i\}_{i=0}^{N-1}$，分别表示进度速率平方、四元数、相位域角速度和四桨推力。外层调整 $\boldsymbol\theta$。通过 $h_i=h_{\boldsymbol\theta}(s_i)$ 将两层关联。若使用节点间平滑表达式，相关导数和最终时间均按该表达式复算。

令 $\mathcal F_{\rm G3}$ 表示冻结的 G3 动力学、推力范围和端点约束集合。完整 G4 拟采用以下约束优化模型，帽号表示模型预测量。

$$
\begin{aligned}
\min_{\mathbf X,\boldsymbol\theta}\quad
&\widehat T_{\rm confirm}\\
\text{满足}\quad
&\mathbf X\in\mathcal F_{\rm G3},\quad
h_i=h_{\boldsymbol\theta}(s_i),\quad h(s)\geq0,\\
&\|\mathbf v_r(t)\|\leq1.60\ {\rm m/s},\quad
\|\mathbf a_r(t)\|\leq1.50\ {\rm m/s^2},\\
&v_i\in\mathcal V_i,\quad
\|\Delta\dot{\mathbf n}_i\|\leq\varepsilon_\omega
\quad\text{（适用的内部接缝）},\\
&\widehat E_{\perp,95}+m_\perp\leq\varepsilon_\perp,\\
&\widehat\phi_{\max}+m_\phi\leq20^\circ,\\
&\|\hat{\mathbf x}(T)-\mathbf p_g\|+m_p\leq0.25\ {\rm m},\\
&\|\hat{\mathbf v}(T)\|+m_v\leq0.50\ {\rm m/s}.
\end{aligned}
$$

其中 $v_i$ 表示接缝处的参考物理速率，$\phi$ 为总倾角，$T$ 为该候选的参考结束时刻。$\varepsilon_\perp$ 是研究用正交误差预算。各项余量 $m$ 按独立校准航线上实测值超过预测值的程度分别估计，保留各自单位。若预测器尚不能可靠估计某一指标，该指标只能用于独立复核，不能声称预测约束已经成立。

另需检查参考相位单调、场地边界、按序过点、末端静止和控制饱和。执行时继续核验实测倾角、碰撞、采样时间、落地及控制权释放。未在规定观测期内确认停稳的候选不能记为零耗时或成功样本。

### 6.2　计算上采用内外两层迭代

分位数、速度集合分支和停稳事件都可能不光滑。建议把候选比较放在外层，连续动力学问题交给内层的 CasADi 与 IPOPT。

| 步骤 | 工作内容 | 输出或拒绝条件 |
|---|---|---|
| 1　基线 | 冻结几何、初态、控制器与限幅，求解 G3 | 保存原始时间律、导出倍率和求解状态 |
| 2　接缝筛查 | 处理时钟接缝，计算几何拼接点候选速度集合 | 无严格可行分支时说明原因，保留所有待检区间 |
| 3　外层提出候选 | 递推闭环误差，进行等时扰动，移动制动起点 | 得到局部时间修正与待检速度分支 |
| 4　内层联合求解 | 在选定分支内恢复时间律、姿态与推力的一致性 | 不可行或求解失败则缩小修正或换分支 |
| 5　完整复核 | 重新检查导出极值、接缝左右极限、航向、推力与误差 | 用最终参考重新预测停稳，拒绝超限候选 |
| 6　选择与执行 | 在预算内选预测停稳最早的合格候选，起飞前冻结 | 无改进时只允许回退至同一验收条件下已通过的参考，否则报告失败 |

首版规划在起飞前完成，执行期间沿用现有几何控制器。所有初始化、优化、预测、复核和回退耗时均计入规划。若预测器尚不能在独立航线上可靠排序，就先保留等时误差实验，暂缓按预测停稳时间选解。

## 7　如何验证每个改进的贡献

### 7.1　对照组与消融实验

| 组别 | TOPPQuad | A 接缝约束 | B 闭环时间分配 | C 可移动制动起点 |
|---|:---:|:---:|:---:|:---:|
| G0 普通计时 | — | — | — | — |
| G3 作者版项目基线 | ✓ | — | — | — |
| G4-A | ✓ | ✓ | — | — |
| G4-B | ✓ | — | ✓ | — |
| G4-AB | ✓ | ✓ | ✓ | — |
| G4-BC | ✓ | — | ✓ | ✓ |
| G4 完整方案 | ✓ | ✓ | ✓ | ✓ |

主表比较 G0、G3、G4。C 共用 B 的预测器，比较 G4-AB 与完整 G4 可单独检验移动制动起点的价值。对 A 另设等时平滑、相同自由度的最小 jerk 跳变调速和单一速度上限对照。对 B 另设按曲率及随机窗口分配的对照。各组共享最终验收规则和评价预算。

### 7.2　已经发现的限制

在 p10 的等时离线试算中，调速候选使用的参考时长为 8.314413 s，比原 G3 多约 3%。局部最小 jerk 调速与投影调速的最大角速度跳变分别为 0.178955 和 0.178952 rad/s，二者极接近，且三处接缝均未通过严格连续性检查。完整的多区间联合优化仍待验证。[^local4][^local11]

若多区间策略在独立路径上与同预算 jerk 对照表现相当，A 保留为可行性诊断。若 B 无法预测局部调时的相对收益，先修正模型。若 C 提前确认后更容易再次越界，应同时报告两类结果。

### 7.3　判定研究收益

1. **等时比较。** 在相同导出参考时长下，比较逐航线正交误差 P95、峰值、RMSE 和航点偏差。建议将正交误差 P95 相对降幅中位数 15% 作为开发目标。
2. **同质量比较。** 冻结误差预算和成功率要求，比较实测停稳确认时间及确认后再越界比例。建议将确认时间缩短 3% 至 5% 作为开发目标。
3. **完整分母。** 先报告所有请求中的预检拒绝、超时、求解失败、回退和执行失败，再对共同成功样本做配对分析。同一母航线的多种几何及重复试验按组汇总。已经分析过的 30 条航线用于开发，最终验证另留未见航线。
4. **计算成本。** 单独报告规划墙钟、仿真跟踪时间和从请求到停稳确认的主机总耗时。第四章的学习热启动仅在优化目标与合格解标准冻结后开展，另与非学习初值对比。

上述百分比为路线图中的开发目标，尚无完整 G4 的实测收益。[^local1]

---

**研究结论边界。** 第三章拟检验固定路径下的闭环误差预测与时间分配能否改善跟踪和停稳。第四章另行研究能否用学习初值减少求解等待。两项结论分别需要独立实验。

**AI 辅助说明。** 本文由 AI 根据项目已有记录、控制器实现及文中列出的文献整理，包含候选模型与数学推导。本次导出只复核现有材料，未新增求解、飞行或训练数据。

## 本地复核材料

以下脚注列出研究工作区中的来源文件，路径相对于本文所在目录。公开仓库中的历史实验表和控制器代码已在正文直接链接。

[^local1]: 实施路线图与开发目标，`../TOPPQuad_20261215/TOPPQuad_实施路线图.md`。
[^local2]: 研究进度，`../TOPPQuad_20261215/progress.md`。
[^local3]: 原始计时边界、闭环预测与校准方案，`../TOPPQuad_20261215/研究方案.md`。
[^local4]: G3 导出复核、等时对照与失败记录，`G3导出与等时对照.md`。
[^local5]: 筛查汇总，`evidence/summary.json`。
[^local6]: 完整推导，`接缝判据与改进方案.md`。
[^local7]: 阈值扫描，`speed/witness.json`。
[^local8]: 航向与执行接口复核，`G3执行接口与网格复核.md`。
[^local9]: 观测算法，`settling_observation.py`。
[^local10]: 单次 AirSim 审计，`observation_pilot_v2/audit.json`。
[^local11]: 逐项数据，`g3_sides_v2/comparison.csv`。
