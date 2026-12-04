# Mixwell Autoresearch Round 2 — Codex 完整执行 Prompt

## 0. 角色、目标和执行原则

你是一名计算机图形学、计算流体力学、数值分析和 GPU 算法研究工程师。请直接在现有 Mixwell 研究工程上开展第二轮 autoresearch，实际阅读论文、检查源码、推导数学、实现算法、运行实验、分析失败并提交研究报告。不要只输出研究计划，不要预设实验必然成功。

研究主题（暂定）：**Compact and Conservative Fluid Brushes for Progressive Physics-Based Mixing**。

核心问题：能否设计具有严格有限影响范围、不可压缩连续流场、良好离散面积守恒与正反向一致性、锐利混合效果，以及高效逐采样 GPU 求值的流体笔刷？进一步研究严格局部化所必需的补偿流动，探索如何在局部性、核心笔刷行为、补偿流动和计算成本之间获得更好的权衡。

本轮允许改变笔刷的连续流场；但必须把新模型的行为差异与数值求解误差分开。优先传统数学和图形学算法，不使用深度学习作为主体，不引入全局流体网格求解，不反复重采样颜色纹理。保留 Mixwell 的任意采样点独立求值、逆向 RDF 复合、任意输出分辨率的优势。

本轮不以重新发现原论文已有的流线不变量、Maxwell 共轭关系、普通 RK4 或一般流函数理论为创新；也不默认简单截断或 Wendland 核足以成为论文贡献。最终应形成可检验的科学结论，包括负结果。

## 1. 现有工程与第一轮证据

仓库：https://github.com/tobyal/paper_dre

已审阅的第一轮快照：`954716086ee3cae74ec337db8951f688b3f3a9f1`；第一轮科学结果 tag `round1-results-v1`，公开复现快照 tag `github-round1-v1`；上游 Mixwell 固定 commit `33d1a1c305628511510e1b7340652b8919c93e34`。运行前检查这些引用是否仍可获取，并记录当前 HEAD、工作树、环境和冻结输入哈希，不假定用户当前工作区正好位于上述 commit。使用 README 指定的已有研究环境（原轮为 ubuntuA6000 / RTX A6000 / EGL OpenGL 4.3），不可擅自覆盖其他项目、改变系统包或干扰共享 GPU 上其他进程；若工作树有用户修改，保留并使用独立分支/worktree。

必须先读：

- `AGENTS.md`, `README.md`, `program.md`, `docs/source_audit.md`, `docs/derivation.md`, `docs/literature.md`, `docs/replication_report.md`, `docs/research_report.md`。
- `experiments/final_assessment.json`, `final_selection.json`, `failures.md`, `framework_corrections.md`, `stress_composition.json`, `gpu_workloads.json`, `scene_performance.json`, `heldout_geometry.json`（位于 experiments/）。
- `mixwell/baseline/official.cpp`, `mixwell/candidates/integrators.glsl`, `integrators.cpp`, `mixwell/reference/ode.py`, `coordinates.py`, `mixwell/bench/acceptance.py`, `metrics.py`, `data.py`, `mixwell/gpu/runner.py`, `mixwell/render/__main__.py`。

第一轮已报告的数据（用于复核而非硬编码结果）：

| 指标 | 官方 B0 | Body RK4 alpha=.2 | Body RK4 alpha=.1 |
|---|---:|---:|---:|
| 开发集 GPU 24,576 条 median ms | .100288 | .082496 | .159168 |
| P99 归一化位置误差 | .0699504 | .000206179 | .0000149922 |
| P99 无遮罩面积误差（可信子集） | .0383578 | .00493096 | .00493047 |
| P99 无遮罩正反向误差 | .00299118 | .000017144 | .0000171661 |

保留 .2 为速度强基线，.1 为精度强基线。另有验证/保留集、22 个通过的测试。查表线性/三次/混合方法分别出现 386/378/220、60、34 项约束违反；CPU 加速不能作为通过的结果。本轮不重复进行无目标 LUT 扫描。第一轮论文图像仅为官方库重建，精确 Figure/Demo 匹配仍 PARTIAL。

主要研究证据：

1. 同一高精度参考解在正常 G0/G3 几何子集中的无遮罩面积 P99 约 8.28e-9，位移遮罩后约 .01707。
2. 100 笔画实验的参考解无遮罩 reverse P99 约 1.74e-10，带遮罩约 .415436（世界单位，32 点）；这是诊断证据，不是全域统计保证。
3. 极端压力输入中，Body RK4 .2 的 ideal P99 约 463.12，guarded P99 约 .00183。官方绝对 guard 改变极小尺度流场。
4. 第一轮端到端离线 pipeline 仅约 1.00–1.05x；不可将 solver microbenchmark 外推为实际帧率提升。
5. 原文 §4.1、式(24)、§7.5 及补充 §1.1 已给出不变量和面积保持的 insertion/cylinder/removal 共轭关系；B3 是相同理想流的另一种求解路径，但有补丁和有限精度误差。不要重复上一轮关于“两个不同连续物理模型”的错误。

## 2. 仓库与实验隔离（强制）

先运行第一轮 README 的冻结校验和 `python -m pytest -q tests candidate_tests`，并在可用 GPU 上复核两档 RK4 与官方 B0 的 standard 性能。若需恢复输入，按 README 在新工作树验证 `repro/SHA256SUMS` 后解包，保留原数据。没有 GPU 时执行 CPU 数值实验并标注 GPU BLOCKED，不能声称实测 GPU 性能。

在独立分支 `research/round2`（若已存在则使用新的带日期分支）下新增 Round 2 模块，不修改第一轮 44 项冻结文件、原评价器、既有实验结果、原 tag 或上游 GLSL。必要的共用适配通过新 wrapper 或复制到 round2 完成，保持第一轮命令正常。不要自动推送远端，除非用户另行明确授权。

建议布局（实际路径可按工程调整，须记录）：

```text
round2/
  program.md
  configs/{benchmark.yaml,acceptance.json,frozen_manifest.json}
  kernels/{original_stable.py,compact.py,wendland.py,optimized.py}
  reference/{ode.py,variational.py,quadrature.py}
  solvers/{body_rk.py,event_skip.py,geometric.py}
  gpu/{kernels.glsl,runner.py}
  bench/{cases.py,metrics.py,evaluate.py,profile.py}
  render/{scenes.py,runner.py}
  tests/
  data/{development,validation,heldout}/
  experiments/{hypotheses.md,results.tsv,grouped_results.tsv,failures.md,runs/}
  docs/{literature.md,derivation.md,baseline_audit.md,research_report.md,limitations.md}
  outputs/{figures,images,fields,metrics}/
```

定义统一接口：`velocity_body(q, kernel, params)`、`velocity_world(q, kernel, params)`、`reverse_drift(p, radius, a, b, kernel, solver, params)`，支持原 mask 对照与新无 mask 模型。沿用现有反向笔画方向 `e=(a-b)/L`、初始中心 b、`Q=[e,rot90(e)]`，零长度返回恒等。结果位移与位置严格区分。所有 CPU/GPU 方法输出等价语义。先写接口和 smoke test；不要另起一套无法和 Round 1 比较的渲染系统。

## 3. R2-A：文献精读与创新性边界

先完成一个有界文献调查，优先 2024–2026 年相关论文，同时检查直接相关早期工作。必须阅读关键公式、算法和局限，而不是仅凭摘要判定新颖性。至少包含：

- Mixwell 原论文 DOI https://doi.org/10.1145/3811312 ，项目 https://dougjam.github.io/mixwell-2026/ ，原文 https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-paper.pdf ，补充 https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-supplemental.pdf 。优先读 Sharp Brush、局部化、插入/移除、时间反演、未来工作；查明是否已有紧支撑或补偿流动构造。
- Ni et al., Representing Flow Fields with Divergence-Free Kernels for Reconstruction (2025), https://arxiv.org/abs/2504.01913 ，https://github.com/Univstar/CFR-DFK 。复核矩阵值 DFK 与 Wendland C4 公式；这是流场重建方法，不直接等同于流体笔刷。
- DDFKs: Fluid Simulation with Dynamic Divergence-Free Kernels (2026 preprint), https://arxiv.org/abs/2601.17693 。检查局部无散度核和模拟代价，不移植整个流体框架。
- Mathematical Marbling, Lu et al. (2012), https://doi.org/10.1109/MCG.2011.51 ；Jaffer, Oseen Flow in Paint Marbling, https://arxiv.org/abs/1702.02106 。检查有限笔画、可逆映射、紧支撑、已有局部剪切和艺术控制方法。
- Regularized Kelvinlets (2017), https://doi.org/10.1145/3072959.3073595 。检查多尺度快速衰减、不可压缩变形和笔刷局部化，与严格紧支撑区分。
- Anchor Flow Maps (2026), https://doi.org/10.1111/cgf.70474 ；Symplecticity-Preserving Prediction of Hamiltonian Dynamics by Generalized Kernel Interpolation (2026 preprint), https://arxiv.org/abs/2601.18364 。检查结构保持表示；只在需要时研究，不重新开启第一轮失败的通用 LUT。
- 搜索 `compactly supported divergence-free vector fields`、`volume preserving localized deformation brush`、`area preserving marbling finite stroke`、`Darwin drift return flow zero net drift`、`compact support potential flow brush`、`geometric integration cusp Hamiltonian flow`、`volume preserving generating function splitting`，覆盖近期及基础工作。记录检索词、日期、有效相关论文、原文位置、代码许可、可迁移算法、重合点与差异；预印本与正式发表区分。无法获取全文就标注，不编造结论。

尤其核查“紧支撑映射的零总位移”“无限长笔画补偿流动”与 Darwin drift/return flow 的已有理论。不要把常见守恒恒等式直接称为原创定理。潜在贡献应是新的笔刷设计、补偿流动可控的构造/约束、快速求值和实测优势的结合。

## 4. R2-B：原始笔刷 Guard 与稳定速度核

### 4.1 数学模型

在归一化笔刷坐标 q=(x,y)，R=||q||，单位笔刷方向 e_x 下，原始理想径向函数：

\[
f_0(R)=1-\frac{R}{\sqrt{1+R^2}},\qquad f_0'(R)=-\frac{1}{(1+R^2)^{3/2}}.
\]

流函数 `psi=y*f(R)`，世界速度（以笔刷速度归一化）：

\[
u=(f+Rf')e_x- Rf'\,\hat q\hat q_x,\quad v=u-e_x.
\]

这里 `v` 是随笔刷坐标速度，`u` 是世界速度。中心 `u=e_x,v=0`；中心有 cusp，连续不意味着处处可微。需要说明 Lipschitz 性、精确流的唯一性和面积保持的适用条件，中心处不要强行定义普通 Jacobian。

原 guard 为 `max(r_world^2,1e-20)`，无量纲 `g=1e-20/eps^2`。待独立验证：在实数算术下，原相对速度满足

\[
v_g(q)=\beta(R)v_0(q),\quad \beta=R/\sqrt{\max(R^2,g)}.
\]

若成立，则 `div(v_g)=grad(beta)·v_0`（理想 div(v_0)=0），guard 可能破坏不可压缩性和尺度一致性，虽然正比例时间缩放保持非零点的流线轨迹。不能把所有极端误差都归因于 guard：另行测量 float32 输入量化、舍入/FTZ、积分误差、世界坐标更新消减。

### 4.2 实现与消融

- A0 原始 world midpoint + guard（原样）；A1 Body RK4 .2/.1 + guard（原样）；A2 同模型独立 guarded f64 reference；A3 ideal f64 reference。
- A4 无绝对 guard 的稳定理想速度核，使用 `hypot`/最大分量缩放、单位方向和可消减形式。原始 f 可写作 `1/(S*(S+R))`，`S=hypot(1,R)`；body 直接计算 `-R/S * e_x + R*f'(R)*(e_x-qhat*qhat_x)`，不要先构造接近 1 的数再减 1。世界漂移用稳定的 u 直接累计，而不是在远场使用 `1+v_x` 或 `q1-q0+ell` 的大数相减。
- A5 在相同 RK4 阶数和步长下比较 guarded/guard-free；在相同世界/相对坐标下比较表达式，避免混合多项改动。中心只在确实为零时特殊处理，不能以阈值抹掉非零 h；记录 GPU FTZ 和不可表示域。极端长轴使用独立轴线参考，不能让参考跨过停滞点。

输出：divergence、尺度协变、平移协变、位置误差、近轴流线保持、成本；按 `R/sqrt(g)` 分组。用高精度相同输入参考区分实际浮点误差和物理 guard 差异。新模型不用绝对世界坐标 guard，若必须保护硬件极端域，应公开数学含义、触发范围及回退成本。

## 5. R2-C：紧支撑无散度核族（第一优先级）

### 5.1 通用构造

取无量纲支撑半径 Rc、核心半径 R0（0<R0<Rc），设计 `f(R)`。定义 `psi=y*f(R)`，世界速度核为

\[
K_f=(f+Rf')I-\frac{f'}{R}qq^T,\qquad u=K_f e_x.
\]

仅在 R>0 使用该表达式，中心用连续极限。对于本轮主候选，要求 `f(0)=1`，`0<=f(R)<1` for R>0，`f'<=0`，`f(R)=0` for R>=Rc；保留核心 cusp `f'(0+)=-1`（或者在有意改变中心的比较方法中标明差异），截断和拼接处至少 f、f' 连续，优先 f'' 连续。用流函数构造保证连续模型无散度（中心按弱意义/适当正则性处理）。这不是离散 RK4 自动严格面积保持的证明。

每个候选必须独立验证 f、f'、f''、两特征值、无散度、局部支撑与中心行为。不要直接乘速度或最终位移遮罩再称为守恒。

### 5.2 必须实现的候选

**C0：原 Mixwell，无 mask / 官方 5–10 radius displacement mask。** 两者均使用原 B0 与强 RK4，另有独立参考。作为同支撑比较，主要使用 Rc=10；可为其他 Rc 构造同样 0.5Rc–Rc 的 mask 对照并明确是扩展基线。

**C1：核心保持的五次截断。**

\[
f_c(R)=f_0(R)\chi(t),\quad t=\mathrm{clamp}((R-R_0)/(R_c-R_0),0,1),
\qquad \chi(t)=1-10t^3+15t^4-6t^5.
\]

R<=R0 时 χ=1，R>=Rc 时 χ=0；导数必须包含乘积法则 `f_c'=f0'*chi+f0*chi'`。核心速度完全一致不代表经过过渡带的最终轨迹一致。最先实现这一无参数复杂度的强基线。

**C2：不同光滑度与过渡形式。** 三次、五次、七次平滑截断；分析端点连续阶数与 GPU 代价，不因多一个平滑阶就声称新颖。先固定核心再比较。

**C3：Wendland DFK。** 按原论文从标量径向函数 phi 构造 `(-Δ I+Hess)phi`，归一化径向响应 `f=-phi'(R)/R`。标准 d=2/3 C4 函数可从 `phi(s)=(1-s)_+^6*(35s^2+18s+3)/3, s=R/Rc` 出发，归一化后径向特征值为 `(1-s)^5*(1+5s)`（自行核对约定）。注意中心 f'(0)=0，平滑模型与原 cusped brush 的近轴停滞/尖锐程度不同；作为独立基线，不假称保持原模型。允许另做 core-preserving Wendland 过渡，但名称必须明确。

**C4：补偿流动可优化的单调截断族。** 作为主创新候选，令过渡区

\[
\chi_\theta(t)=1-\frac{\int_0^t w_\theta(z)\,dz}{\int_0^1 w_\theta(z)\,dz},\qquad
w_\theta(t)=t^2(1-t)^2\sum_{k=0}^m a_k B_{k,m}(t),\quad a_k\ge0,\ \sum a_k=1.
\]

其中 B 为 Bernstein 基函数，m=2/3/4 起步。用多项式积分构造解析 χ 和导数；单调性由非负系数保证，端点一二阶导数为零；均匀系数退化为 C1。优化 a_k 以及 R0/Rc，不要自由拟合违反数学约束的速度表。可探索其他满足同约束的低阶函数，但控制参数数目，优先可解释设计。

首轮扫描 Rc∈{3,5,7.5,10,15}，R0/Rc∈{.25,.5,.75}；优先 Rc=10、R0=5，再拓展。低成本 screening 先比较几何及漂移再对 Pareto 候选运行 GPU。Rc 是明确的代价和局部性预算，不得通过无限扩大 Rc 宣称解决局部化。

## 6. R2-D：补偿流动、零净位移与逆向核设计（研究主线）

### 6.1 验证严格局部化的数学约束

设 F 是平面上的面积保持可逆映射，且在有界区域 Ω 外为恒等，适用正则性/可积条件满足。由可逆性知 F(Ω)=Ω（忽略边界零测集），由变量替换可得

\[
\int_\Omega (F(p)-p)\,dp=0.
\]

对于移动紧支撑核的一次有限直线笔画，Ω 可取支撑圆沿路径扫过的 capsule；在 capsule 外精确映射为恒等。验证有限笔画的总位移积分及局部压缩与膨胀的关系。强调零总位移是必要条件，不足以证明局部面积守恒；它也不是所有不紧支撑的面积保持变换所满足的无条件性质。

### 6.2 无限直线漂移的补偿约束

笔刷坐标下定义

\[
h=y(1-f(R)),\qquad v=(-h_y,h_x),\quad V=h_y=1-f(R)-\frac{y^2}{R}f'(R).
\]

对主候选，非中心处 V>0，h 固定时 y(x,h) 唯一（轴线单独处理）。在支撑圆外，h=y，V=1。完整穿越的**正向纵向净漂移**定义为

\[
D(h)=\int_{-\infty}^{\infty}\left(\frac1{V(x,h)}-1\right)dx,
\]

|h|>=Rc 时 D=0；h=0 可能存在无限停留/奇异行为，不能当成普通穿越轨迹。对非零 h，积分只需支撑区；x 边界为 ±sqrt(Rc²-h²)。利用 dy/dh=1/V，验证在可积、可交换积分的条件下：

\[
\int_{-R_c}^{R_c}D(h)\,dh=0.
\]

证明建议：固定 x，h=±Rc 处 y=±Rc，于是 `∫(dy/dh−1)dh=0`；证明或数值检查中心奇异积分可积性，再交换积分。原始非紧支撑 Maxwell 漂移不应直接套用此紧支撑结论；调研 Darwin drift/return flow 和无限域极限顺序。若某候选无法满足单调 V 或可积条件，明确公式适用范围并单独处理，不强行套用。

定义 `M+ = ∫max(D,0)dh`、`M- = ∫max(-D,0)dh`；守恒要求二者相等（在上述条件下）。测量正负峰值、负补偿所在位置、宽度、能量 `∫D_-² dh` 及核心漂移保持。对于可证明 D_- 支持在宽度 w 的集合中，可用 `||D_-||∞ >= M-/w` 和 Cauchy-Schwarz 得 `∫D_-²>=M-²/w`，研究其对局部性设计的约束；不要把这些基本不等式直接当原创。不能只最小化负流动而使所有搅拌趋零。

### 6.3 实验与自动优化

- 用独立 f64 一维求积/求根和二维 DOP853 比较 D(h)，从 h≈0 的对数采样到 Rc 外；对中心附近积分用变量替换与自适应求积，报告误差估计/尾部，不得把遗漏轴附近贡献误认为守恒。
- 固定 h 采样、完整穿越时间和有限笔画 L/eps，区分有限笔画与无限净漂移；长笔画测试要确保真正完成穿越，近轴粒子未离开支撑则不能作为 D(h) 真值。
- 使用原 Mixwell 原始无限漂移以及未遮罩高精度有限笔画参考作为行为目标，同时比较官方 mask 和 C1；三者意义不同。对官方无限线 RDF 的中心正则化明确标注，不直接当无补丁理想解。
- 定义核心行为误差：有限笔画的归一化坐标差和漂移曲线差 `∫_{h_min}^{h_core} w(h)|D_c-D_orig|² dh`（h_min 与权重固定并报告）；另对最小 h 分组、核心 cusp、边界长度及变形强度评价。核心速度相同不能替代整体行为比较。
- 目标为固定 Rc 的多目标 Pareto 搜索：最小化核心行为误差、负补偿峰值或能量、GPU 核成本；约束数学有效性、面积/可逆性、保留实际混合。分区域记录补偿是否引入新伪影。可先用 scipy optimize、无导数小规模搜索或参数网格；不使用大型训练过程。
- 固定 `M+` 或核心正漂移/拉伸等行为下限，防止低流动幅值的退化解。优化前以 C1、C3 的 pilot 结果确定阈值与量纲，在冻结文件中记录。不要仅比较优化目标中的指标；使用未参与优化的长度、图案、h 样本检验。
- 最终报告同 Rc 的最优候选是否实质优于 C1，若不优则保留简单模型，并说明补偿流动是不可避免的还是可以更好地分布。负结果同样交付。

## 7. R2-E：紧支撑流场的快速、结构保持求解

### 7.1 强数值基线

使用第一轮 Body RK4 .2/.1 适配新 f，在相同 f、guard-free 条件下扫描少量步长（.05/.1/.2/.4）；对新模型单独生成参考解。强基线不允许使用官方世界坐标 B0 的大误差放宽候选约束。

### 7.2 精确支撑剪枝与进入/退出（必须）

对固定半径直线移动，世界速度在 R>=Rc 时为零，相对速度为 (-1,0)。若采样点到整条笔画的线段距离>=Rc*eps，则精确映射恒等（边界速度为零）；不是额外位移遮罩。外部进入前直接跳过相对直线运动，世界漂移保持 0。

在相对坐标中，|y|<Rc 时 `x_b=sqrt(Rc²-y²)`；对于 x0>x_b，进入时间 `s_entry=x0-x_b`。若总剩余距离不足进入时间，则无世界位移。若在后方且仍远离、切向擦过或 |y|>=Rc，则无未来进入。对内部流线 h!=0，理想退出位置 `x_exit=-sqrt(Rc²-h²)`，退出后直接解析跳过剩余长度，世界漂移不变。轴线中心/停滞点和 h≈0 未离开区域的长笔画必须保留正确分支，不允许跳过真实停留时间。

实现分级：E0 整段 capsule 早退；E1 解析 entry + 内部 RK4；E2 entry + exit event 定位（使用受控 event bracket/refine、步长约束或独立 time-of-flight 检验，不能直接接受数值越界再伪称精确）。保持方向反转一致的事件语义，检查切线/边界/笔画端点和出入域后的位移累计。记录 event 定位成本、内部步数、skip 比例、最大循环次数；超时/异常必须显式记录，不得静默截断轨迹。

验证无事件跳跃的同核高精度参考与事件版本的一致性，确认不是改变物理模型取得加速。证明/测量什么情况下成本不随远场路径长度增长，不能对近轴停留轨迹做无条件复杂度保证。

### 7.3 结构保持求解（有界探索）

在可微区域二维流场是 Hamiltonian 系统。比较固定步长隐式 midpoint（迭代残差、失败回退与实际耗时均记录）、对称构造或基于 h 的流线坐标求积。隐式 midpoint 在适当光滑性、精确隐式求解和固定步长时保持辛结构；状态依赖步长、事件截断、有限迭代及浮点都可能破坏这一性质。不要将直接流线投影、对称步进或“返回一个 inverse 函数”误称为严格面积保持。

可选研究：对于 h!=0，构造 `T(x,h)=∫dx/V`，精确流由 (T,h) 平移；仅在前两类方案通过后考虑紧支撑的区间时间/延迟局部近似、单调反演或生成函数。避免第一轮绝对 T 和位移的大数相减；普通插值不能自动保持面积。不要重复大规模通用 LUT 参数扫描。对近轴专门求解和不连续分支报告条件数/误差。

若结构保持求解成本过高，保留稳定 RK4 + 精确外部跳跃，给出近似面积误差而非严格离散保证。目标是数值/渲染实际收益，而不是为了复杂数学强行使用隐式求解。

## 8. 独立参考、Jacobian 与新 Benchmark

### 8.1 独立参考

新模型每一种参数对应独立参考 `F_ref^model`；不得沿用原始 Mixwell reference 充当新模型正确性真值。参考实现不得调用候选 C++/GLSL 或其插值表。采用 float64 DOP853（原轮 rtol=1e-10、atol=1e-22、max_step=.5 起步，按新核光滑度和尺度做独立收敛验证）、收紧容差/步长子集，以及 h 参数化独立求积/轴线专用解。注意中心尖点、极小 h、强拉伸误差、事件过渡；无法认证的参考单独标记 unresolved，不把它们当成通过。

### 8.2 Jacobian 与面积守恒

定义 J=dF/dq，积分变分方程 `J'=Dv(q) J, J(0)=I`；解析或独立自动微分得到 Dv，必要时使用 SymPy 生成式并进行独立数值核对。对于最终位移 mask，要包含 `I + m J_d + d grad(m)^T` 的完整链式导数。对实际数值映射使用 AD 或离散积分器的链式法则，步长依赖和事件/分支导数不可遗漏；连续参考 J 不等于实际离散算法的 J。必要时采用同输入多尺度有限差分与高精度小样本复核；强拉伸时矩阵行列式可能严重消减，报告条件数/奇异值、参考可信区间，不能用理论 det=1 替代实测。中心非光滑点及精确分支切换处单列。`exp(∫div v)` 是连续理论诊断，不是独立离散面积证据。

补充全局面积指标：追踪自适应细分的多边形边界，计算变形面积；多颜色封闭颜料区域质量守恒（使用足够大的固定 padded domain，避免出画布导致假损失）。高分辨率多采样收敛；固定低 spp 不能证明守恒。局部 det<=0、折叠和无效值单独统计，局部正 det 不等于全域单射证明。

### 8.3 两套误差必须分离

- 求解误差 `E_solver=||F_candidate-F_ref^same_model||/eps`。
- 行为误差 `E_behavior=||F_ref^new_model-F_ref^original||/eps`，分别对原始 ideal/unmasked 和官方 masked 参考。明确有些行为变化正是研究目标，不能按原轮同模型门槛混用。
- 面积 `|det J-1|`、forward+reverse 实际恢复误差、h invariant、同笔画分段的 semigroup 一致性（相对坐标或正确平移后的世界映射）；后两者只在对应模型和定义域成立。对遮罩的正反笔画误差不是不存在逆函数的证明。
- 支撑泄漏：capsule 外世界位移、边界连续性、进入/退出误差；对要求严格支撑的候选，外部应在有效表示域内直接返回零。
- 补偿流动 D(h)、M+、M-、零总位移积分、最大负漂移、补偿能量；另测混合强度（边界长度、局部拉伸、细丝宽度/频谱、颜色质量），防止恒等或弱笔刷作弊。
- 所有位置误差报告 mean/RMSE/P50/P95/P99/max、无效数、worst input；按长度、半径、区域及 mask 分组；不能用 pooled P99 掩盖困难分组。

### 8.4 数据设计和保留集

复用第一轮开发数据做历史对照；第一轮 heldout 已公开，不再视作新研究的保留集。Round 2 生成新数据：development/validation/new heldout，独立种子，例如 202612041/202612042/202612043，实际以冻结配置为准。保留测试脚本和数据不参与调参，候选锁定后才执行，禁止失败后在同一 heldout 上重新选参数。

长度 L/eps 开发集 {0.1,1,2,5,10,20,50,100}；验证使用非网格长度 {0.3,3,7,15,35,75}；新 heldout 至少包括未见长度、方向、尺度、支撑比例和操作序列；若某模型只适用于固定 Rc，则按该模型域独立设计 holdout，不要求未定义参数泛化。压力测试 L/eps=200/500，eps=1e-3/1/1e3，平移与旋转，极小横向偏移、精确中心与轴线、零长笔画、非有限输入（拒绝）。

区域：普通核心、近轴/停滞、核心接缝 R0、支撑接缝 Rc、capsule 边界/端点、外部、穿越后离开、切向擦过、长笔画停留、远场、尺度旋转。接缝两侧设置对数距离分层；不能只均匀随机采样。建议 smoke 256–512；quick 2,048–4,096；standard 20k–40k；heldout 同量级。几何样本每区域/长度足量分层，记录独立参考可信率。长序列 100/1000/4096 以上点的分层抽样可根据参考耗时分级，至少明显超过原轮 32 点；若算力不足明确样本量和适用范围。GPU 吞吐量 65,536/262,144/1,048,576 样本，保持固定输入和输出消费。

## 9. R2-F：长操作序列、图案与 GPU 性能

### 9.1 复合和视觉实验

保留原有场景 single/cross/nonpareil/birdwing/random20/random100/zoom。新增固定种子 20/100/500/1000 笔画序列，分为稀疏、聚集、交叉、重叠、反向循环、近轴重复；使用至少三个独立种子/路径族，并按复杂度逐级扩大。对同一操作序列比较官方 mask、原 unmasked、紧支撑五次、最佳紧支撑候选，采用同颜色种子、笔刷半径、长度、支撑半径及采样点。面积/颜色质量统计使用 padding，不仅在裁剪画面内。

保留无限笔画/周期梳理的独立语义：官方 `rdLine1DS` 及 parallel comb 不会自动因替换有限 `rdSegment` 而变成新核。对原混合 Birdwing 同时报告有限笔画替换版（其他无限 RDF 完全固定）和可选的完整新核漂移版。若做新的周期梳理，使用对应 D(h) 的 shear，验证面积保持和反向操作；不要把改变图案规则的差异当 solver 改善。

渲染 quick=256²/1或4 spp，standard=512²/4、16 spp，final=1080p/16 spp 和局部高倍缩放；参考裁剪做 64/256/1024 spp 或更高直到误差趋势可接受。相同样本的颜色/坐标比较，输出图像、误差图、漂移/守恒场、拉伸图、补偿流动可视化与边界曲线。PSNR/SSIM 对独立参考与对原模型分别标注；不同模型的图像不同不意味着错误。挑选典型与最差场景，不能只展示成功图片。

### 9.2 性能必须可解释

真实 GPU 上使用同一 EGL context、预编译 shader、固定持久 buffer、5 次预热和至少 15 次交替/随机顺序计时，GPU timer query 与 CPU wall clock 分开。记录 GPU/driver、分辨率、spp、方法、采样数量、时钟/负载（能读取则记录）、median/p10/p90、失败；速度比较用同模型同精度，另报告应用级同任务的跨模型对比。测量原官方与强 BodyRK4，不只选较弱 B0。输入负载包括 active、mixed lengths、masked/compact mixed、空间有序与打乱、近轴高负载；记录内部步骤和事件跳过数（CPU 步数不是 GPU 硬件计数）。

增加持久渲染 frame-loop：把 context、编译、缓冲分配、采样、GPU 计算、回读、PNG/NPZ 编码/磁盘分开。固定画面 512²/1080p、1/4/16 spp，固定随机样本，比较 GPU device、持久帧时间和完整离线 pipeline 三类指标。若 profiler 可用，测实际 GPU occupancy/branch divergence/寄存器；否则明确未测。不能通过减少有效采样、降低精度、改变场景或不消费输出取得加速。

## 10. R2-G：评价、预算、接受与停止条件

### 10.1 冻结协议

先完成 Round 1 校验、原模型 guard 诊断和独立参考的正确性检查，再实现 C1/C3 的 pilot、生成新开发/验证数据并制定任务专用门槛。正式搜索前冻结评价代码、数据、初始参考算法、分组、误差容忍、计时协议、行为约束、预算与预注册候选；写 SHA256 manifest。参考缓存按 kernel/参数签名生成，不是允许 candidate 修改参考算法。发现独立可复现的框架缺陷时，可以版本化修复、保留旧记录并全部重测受影响方法；不得按候选表现事后放宽门槛。选择时不使用新 heldout。

建议起始挑战目标（不是现成实验结论，pilot 后冻结实际阈值）：

| 目标 | 建议判定 |
|---|---|
| 物理层 | 证明或核实无散度与有限支撑，边界连续，中心有效，清楚说明正则性条件 |
| 同模型数值正确性 | 分组位置与结构指标不差于同模型调优 RK4 强基线的冻结容差；零未解释无效值 |
| 守恒改进 | 相同 Rc、相同核心行为预算下，典型/独立长序列面积或正反向误差相对原 mask 降低至少 10x 作为挑战；与各自参考比较并排除退化弱笔刷 |
| 核设计改进 | 同 Rc 相对 C1 至少一个补偿/核心行为指标有实质改善（例如 10%），其余满足预定非劣约束；跨验证集成立 |
| 支撑加速 | 相同新模型同精度相对朴素 Body RK4，典型长笔画 GPU 1.5x 为挑战；常规工作负载不出现不可接受退化 |
| 应用性能 | 追求持久 frame-loop 改善；若不加速但守恒/视觉显著改善，仍可独立评价几何贡献，不宣称实时更快 |

不能以一项加权总分掩盖失败，保留 correctness hard gates 与多目标 Pareto。先筛除数学无效、无穷/NaN、参考不可信和严重折叠方案；区分 `PASS_PHYSICS`（连续理论）、`KEEP_ACCURACY`、`KEEP_SPEED`、`KEEP_DESIGN_PARETO`、`REJECT`、`BLOCKED`。离散精度改善不得被称为严格离散守恒；若仅获得连续守恒和近似数值结果应如此表述。指标阈值、基线、容差来源、硬件计时和样本置信限制一并保存。

### 10.2 Autoresearch 预算

建议不超过 24 组主假设（参数 sweep 算一组但保留所有配置），预算初始分配：Guard/稳定性 3，紧支撑基线与光滑度 5，补偿分析和核参数优化 7，解析 entry/exit 与结构保持求解 7，跨模块组合 2。参考建设、复现和最终评估不计入候选组。每组先用 quick 验证，常规候选目标 5–30 秒，昂贵独立 reference 缓存离线生成，标准验证目标 1–3 分钟（以真实硬件为准）。若无法达到这些时长，记录 profile 并降低 screening 规模，但保持最终冻结测试规模和公平性。设置每个 kernel 调用的最大步数/资源限额，异常不得默默吞掉。

每轮实验必须：
1. 在 `hypotheses.md` 先写研究假设、数学理由、预期可被证伪的现象、比较对象。
2. 在 candidate 范围内做最小可解释改动，保存 diff、commit/hash、配置、指令、环境、随机种子、输出日志与输入签名。
3. 运行单元测试与 quick 数值；无效或违反硬门槛立即拒绝，记录具体失败分组。
4. 对通过者运行标准集与公平 GPU 对照，记录运行时间、误差、资源成本、fallback/失败数；成功后只保留 Pareto 候选并运行验证集。
5. 根据真实数据决定下一组假设。成功/失败全部保留；不修改原始 baseline、冻结 benchmark、参考、测试样本和门槛来获得好结果。
6. 三组本质相同的方法连续失败且无新机制时停止该支线；如果新核不能在冻结行为约束下改善守恒，优先报告 tradeoff，不无止境扩大支撑或弱化笔刷；如果时间反演/隐式法失败，保留简单 RK4。预算耗尽、关键科学假设被否证或没有可验证改进即停止候选搜索。
7. 最终候选签名、参数和选择理由固定后执行新 heldout 一次；失败时如实标注，不在原 heldout 上继续调参。

建议实验编号：A01 继承核对；B01 guard 公式与散度，B02 stable ideal，B03 尺度/极端；C01 quintic，C02 cubic/septic，C03 Wendland，C04 support/core sweep；D01 有限总位移，D02 无限漂移零矩，D03 补偿下界，D04 Bernstein 优化，D05 Pareto/独立验证；E01 capsule，E02 entry，E03 exit，E04 固定步隐式 midpoint，E05 可选流线/延迟；F01 序列，F02 图像，F03 持久 GPU，F04 消融；G01 final heldout 与总结。顺序可根据结果调整，但必须在任何改变目标前记录。

## 11. 最终交付物与研究判断

交付完整可运行代码、固定依赖/运行命令、数据生成脚本、独立 reference、benchmark、所有成功/失败日志、可复核指标原始值及图像。必须有一条 smoke 命令、一条标准实验命令、一条复现最优方案命令，确保第一轮原命令仍可运行。提交前在独立干净环境或工作树复核（无可用权限/环境则明示）。不要只提交汇总表或未运行的伪代码。

`round2/docs/research_report.md` 用中文，包含摘要、研究问题、相关工作及新颖性限制、严格公式与证明条件、实现/复杂度、全部候选对照、失败原因、独立测试、局限性与下一轮建议。`derivation.md` 专门验证 guard、流函数、零总位移、D 积分和 event 条件。`results.tsv` 每行含 run_id、hypothesis、model/kernel/params、Rc/R0、solver、backend/dtype、suite/split、mask、reference_id、runtime、E_solver、E_behavior、area/reverse/invariant、M+/M-/D_neg、mixing、outside leakage、invalid/fallback、precompute/memory、status、理由、commit。分组明细独立表；未测用 NA，不编造。记录所有新文件与重要产物校验值。

最终至少回答以下科学问题：

1. Guard 对原模型的散度、尺度一致性和近轴漂移究竟有什么影响？稳定 ideal 核能修复哪些问题，哪些来自输入量化或不可表示域？
2. 与原官方 mask 相同影响范围下，简单流函数截断在连续数学与实际离散计算中分别改善了什么？
3. 紧支撑面积保持所要求的补偿流动，在有限笔画和完整穿越漂移中是否得到独立验证？零积分误差是否可由求积误差解释？与已有文献的重合是什么？
4. 在相同支撑半径和核心混合约束下，优化核相对简单五次、Wendland 是否有真正的 Pareto 优势？代价是什么？
5. 精确外部跳跃是否在相同新模型和相同精度下加速，哪些输入（近轴、密集、短笔画、事件附近）无法受益？
6. 连续不可压缩与离散面积保持之间的差距多大？结构保持积分器是否真的优于强 RK4？
7. 100–1000 次操作后，面积、颜料质量、可逆性、细丝边界与速度的实际变化如何？在新 heldout 是否成立？
8. 哪些贡献已存在于 Mixwell/Marbling/DFK/Darwin drift 等前人工作中，哪些只是数值优化，哪些有希望构成独立图形学贡献？

建议最终决策：
- 如果优化核在同 Rc 下明显改善核心/补偿 tradeoff，并保持守恒、视觉和效率：第三轮聚焦该构造、理论界与应用表达能力，进一步系统查重。
- 如果简单 C1 已足够、复杂核无优势，但守恒和事件加速收益显著：以局部守恒笔刷与高效流动映射组合为候选主线，检查是否有足够独立创新；不能仅以常规截断和 RK4 称为顶会成果。
- 如果守恒收益成立但速度/视觉退化：诚实保留质量—速度 Pareto，第三轮考虑更好的结构保持局部映射或补偿设计，不预设发表价值。
- 如果核心行为约束与紧支撑的补偿代价导致显著退化：把 tradeoff 和反例作为成果，停止此支线，考虑第一轮后备方向（时间延迟逼近、长序列复合或采样性能），不要为维持主题制造正面结果。

现在开始。先完成 R2-A 并实际运行第一轮复核；随后按上述协议推进。报告实际结果，而不是承诺未来结果。遇到依赖、全文、GPU 或权限阻碍，记录具体原因，完成剩余可执行任务，不伪造数据或越权修改环境。未经用户明确授权不要推送远端或覆盖第一轮产物。
