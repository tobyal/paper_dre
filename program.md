# Mixwell Autoresearch — Round 1

**研究主题：Fast and Structure-Preserving Flow Maps for Mixwell Brushes**  
**任务性质：原论文复现 + 有限直线笔画求解器的自动化研究**  
**执行对象：Codex / Autoresearch Agent**

## 0. 执行总则（必须遵守）

你是一名负责传统计算机图形学、数值分析和 GPU 算法的研究工程师。本任务不是撰写一份研究建议，而是在当前工作目录内实际完成代码、测试、实验、结果记录和总结。先检查现有文件与 Git 状态，尊重用户已有修改，不覆盖或删除用户文件；若目录为空，再初始化独立研究仓库。不要未经授权推送远端、安装系统级依赖或启动付费资源。

本研究以 Mixwell 为基线：Doug L. James, Ethan James, *Mixwell: Sharp 2D Fluid Brushes for Progressive Physics-Based Mixing*, ACM TOG 45(4), 2026, Article 79, DOI 10.1145/3811312。

**任务分为 Replication（P0–P5）和 Research（R0–R5）。先完成并冻结复现基线，才允许在同一实验框架下开展候选算法性能搜索。** 文献阅读、数学推导和独立正确性测试可以提前并行准备，但不得将未通过复现验收的代码作为性能基线。

核心研究问题：在固定原始 cusped regularized Mixwell velocity kernel 的条件下，能否利用二维流动结构，构造比官方 Adaptive Midpoint 更高效、更稳定、且误差可控的有限笔画流动映射？

本轮的三个目标：

1. 复现官方速度核、默认积分器、RDF 遮罩、无限笔画和代表性复合纹理，建立 CPU 与可用 GPU 的基线；建立独立 float64 参考解。
2. 探索低成本积分器、流线不变量、降维求解、时间坐标及其快速反演。优先得到速度–精度 Pareto 改进，而非单纯调整参数。
3. 分离连续模型、积分误差、空间遮罩和浮点误差，测量面积守恒、可逆性及流线保持情况，为后续紧支撑笔刷研究提供依据。

本轮禁止把新物理核、缩短笔画、降低采样数、扩大误差容忍度等伪装成原模型的加速。暂不开发完整编辑器、深度学习模型、3D 流体求解、复杂逆向设计、长序列 BVH 或新笔刷形状。紧支撑新核属于下一轮，当前只做误差诊断。局部遮罩保持官方设置；无遮罩版本单独用于物理与数值研究。

**默认预算（可由研究负责人在启动前修改）：** Research 阶段最多 24 次有意义的候选实验（不计 smoke test 和必要的复现测试）；连续 3 次无效尝试后换研究假设。单轮 quick benchmark 尽量控制在 5–30 秒，标准评估尽量控制在 1–2 分钟；首次参考解生成、编译、完整验证和高质量渲染不计入 quick benchmark。若本机耗时不同，先记录并按实际情况固定预算，不通过减少必要测试来伪造性能。若本轮不能找到达标方案，保留负结果、解释原因并提交完整报告，不能虚构加速或宣称一定取得论文贡献。

## 1. 官方资源和文献任务

### 1.1 官方材料（P0 必读）

- 项目主页：https://dougjam.github.io/mixwell-2026/ （包含论文、补充材料、演示及库）
- Git 仓库：https://github.com/dougjam/mixwell-2026
- 原论文：https://doi.org/10.1145/3811312
- 复现说明：https://github.com/dougjam/mixwell-2026/blob/main/REPLICABILITY.md
- GLSL Lite：https://dougjam.github.io/mixwell-2026/code/glsl/MixwellBrush/
- GLSL Full：https://dougjam.github.io/mixwell-2026/code/glsl/Mixwell/
- 官方图案：https://www.shadertoy.com/view/sfGGzV （Marbling Patterns；论文 Figs. 23、25–27）
- 官方笔刷：https://www.shadertoy.com/view/WcdXDn （Mixwell Brush；Figs. 7、11、21）
- 官方有限笔画对照：https://www.shadertoy.com/view/NfK3RK （Brush vs Newton；补充材料的奇异性对照）
- 官方 Maxwell 时间函数：https://www.shadertoy.com/view/XXdfz4 （可选深入）
- 官方椭圆积分演示：https://www.shadertoy.com/view/XXtBD8 （可选深入）

先通过 `REPLICABILITY.md` 与固定版本的源码核实文件路径、函数签名、许可证、编译方式和场景参数。发布代码为 MIT License，复制时保留版权与许可。下载并阅读主论文与补充材料；重点是速度核构造、有限笔画积分、RDF、无限笔画、时间反演及实验设置。若下载受限，记录真实失败原因和可取得的源码/文献范围，不要把摘要当作完整论文，也不要假造截图。

### 1.2 本轮相关文献（研究前完成摘要级初查，关键方法尽量阅读正文）

| ID | 文献 | 本轮提取的内容 |
|---|---|---|
| L1 | D. Stelter, *Anchor Flow Maps: Efficient Sampling and Approximation of the Entire Flow Map*, CGF, 2026, https://doi.org/10.1111/cgf.70474 | 流动映射降维和函数表示；比较本轮利用定常二维流线不变量的方案与其高维时间域分解，不预设两者等价。 |
| L2 | Herkert, Ehring, Haasdonk, *Symplecticity-Preserving Prediction of Hamiltonian Dynamics by Generalized Kernel Interpolation*, 2026, https://arxiv.org/abs/2601.18364 / https://doi.org/10.1080/13873954.2026.2706245 | 基于标量势/生成函数的结构保持近似；本轮借鉴约束思想，不直接移植高维核插值系统。 |
| L3 | Driscoll, Nakatsukasa, Trefethen, *AAA Rational Approximation on a Continuum*, SISC 2024, https://doi.org/10.1137/23M1570508 / https://arxiv.org/abs/2305.03677 | 自适应采样与有理逼近；用于研究时间函数的分段近似，特别检查极点和单调性；不默认适用于二维参数。 |
| L4 | Ni et al., *Representing Flow Fields with Divergence-Free Kernels for Reconstruction*, 2025, https://arxiv.org/abs/2504.01913 | 紧支撑无散度核的数学构造；只作为遮罩诊断及第二轮备忘，不改变本轮固定速度核。 |
| L5 | 原 Mixwell 主文及补充材料 | 区分经典圆柱 Maxwell 时间反演与正则化 Mixwell kernel；核对本轮推导是否已经在原文/附录出现。 |

在 `docs/literature.md` 中记录每篇文献的 DOI/URL、版本、阅读范围（摘要/正文/源码）、与现有方法的区别、可迁移公式/方法及具体实验编号。进一步检索 2024–2026 年与 `regularized potential flow brush`, `streamline coordinates time-of-flight`, `Hamiltonian flow rectification`, `area-preserving flow map approximation`, `monotone rational approximation` 相关的工作，并追踪关键经典来源。对流线坐标、Hamiltonian rectification、time-of-flight 及辛坐标变换等成熟数学工具，不得宣称其本身是新发明。创新性需要来自针对本问题的专门构造、数值稳定性、误差控制与 GPU 实验。若发现同一正则化模型已有相同解析解，立即记录，改为复现和公平比较，不声称独创。

## 2. 工程布局与运行环境

建议目录（已有合理结构可复用，必须明确等价路径）：

```text
mixwell-autoresearch/
  AGENTS.md                     # 执行边界、禁止修改的文件
  program.md                    # 本任务书
  README.md                     # 环境和一键运行说明
  pyproject.toml / requirements.lock
  upstream/                     # 固定官方源码，只读；保留 LICENSE 和 commit
  configs/
    replication.yaml
    benchmark.yaml              # P5 冻结的场景、种子、阈值、计时配置
  mixwell/
    baseline/                   # 官方算法的忠实 CPU 移植与 Shader 包装
    reference/                  # 独立 float64 DOP853 / 高精度验证
    candidates/                 # R1–R4 唯一主要算法修改区域
    gpu/                        # 统一 GPU dispatch、Shader 编译与计时
    render/                     # 固定颜色函数、场景、采样器
    bench/                      # 不允许候选算法更改的评价器
  shaders/
    baseline/                   # 原始 Shader/最小兼容包装
    candidate/                  # 候选 GPU 实现
  tests/
  data/
    cases/                      # 固定输入及分组
    reference/                  # 参考解与不确定性信息
    scenes/                     # 固定场景配置及随机样本
  docs/
    source_audit.md
    derivation.md
    literature.md
    replication_report.md
    research_report.md
  experiments/
    hypotheses.md
    results.tsv
    failures.md
    runs/                       # 逐次实验 JSON、日志、图像、版本
  outputs/
    baseline/
    best/
    figures/
```

Python 3、NumPy、SciPy 作为最低依赖，Numba/C++ 可作为同一 CPU 编译后端的性能实现。GPU 选择本机已有且可稳定运行的后端：优先直接使用 GLSL Compute（如 OpenGL 4.3+ / ModernGL/EGL）或无头 GLSL fragment（含 float render target）；macOS 等不支持相应后端时，可使用已有的 WebGPU/WGSL、OpenCL 或其他等价方式，但保留原始 GLSL 的输出对照，并记录移植差异。不要因安装复杂环境而将首轮变成图形 API 工程项目。先探测真实硬件、驱动、GPU API、计时能力和是否为软件渲染（如 llvmpipe）。没有可用真实 GPU 时继续 CPU 验证，GPU 结论标为 `BLOCKED_GPU`，不以 CPU 时间冒充 GPU 时间。

环境记录：OS、CPU、GPU、内存、Python/编译器、库版本、GPU 驱动、后端、浮点精度及 fast-math/FMA 设置、upstream SHA、项目 Git SHA、时间戳、随机种子。不要将首次 Shader/Numba 编译时间混入稳态执行时间；另行报告编译和启动成本。

源码可按以下思路固定（命令需结合当前工作目录，已有项目先检查，不覆盖）：

```bash
git clone https://github.com/dougjam/mixwell-2026.git upstream/mixwell-2026
git -C upstream/mixwell-2026 rev-parse HEAD
# 保存实际 SHA、许可证、源码哈希；后续始终使用该版本。
```

在 P0 实现或核实如下 CLI 合同（命令是要求建设的接口，而不是假定已经存在）：

```bash
python -m mixwell.env
python -m pytest -q
python -m mixwell.bench generate --config configs/benchmark.yaml
python -m mixwell.bench reference --config configs/benchmark.yaml
python -m mixwell.bench run --method baseline --suite smoke --backend cpu
python -m mixwell.bench run --method baseline --suite standard --backend gpu
python -m mixwell.render --method baseline --scene birdwing --res 512 --spp 4
python -m mixwell.bench run --method candidate --suite quick --backend cpu
python -m mixwell.bench run --method candidate --suite standard --backend gpu
python -m mixwell.bench report --run-id <id>
```

允许使用等价命令，但 README 必须给出实际可运行的完整步骤。每次运行有唯一 ID、退出码、JSON 指标文件和日志。禁止让候选代码修改评价器或预先写入成绩。

## 3. P0–P5：原论文复现与验收

### P0：官方环境与源码审计

- 固定官方仓库版本，确认源码、许可证和复现说明；记录原论文与补充材料阅读情况。
- 优先运行官方 Mixwell Brush、Brush vs Newton、Marbling Patterns 三个 Demo。记录分辨率、模式、交互参数、采样状态；能取得源码时按原参数在离线渲染中复现。
- 官方 Web Demo 若无法访问或当前环境无浏览器，记录阻塞；可以用官方 shader 库在本地重建确定性场景，但必须明确标为“基于官方库的重建”，而非完全一致的官方 Figure 复现。不能用自己生成的图片充当官方截图。
- 在 `docs/source_audit.md` 中写出函数调用图的文字说明、源码路径、行号/提交号、数值保护、默认常量、是否使用正规化或实际世界坐标。

预期重要入口（以固定源码为准）：

| 函数 | 用途 |
|---|---|
| `getMixwellBrushMatrix()` | 原始正则化速度核，中心附近有 `max(R2, 1e-20)` 防护 |
| `rdMixwellBrushAdaptiveMidpoint()` | 从 b 向 a 反向移动笔刷；0.10 自适应系数 |
| `rdSegmentMBrush()` | 未遮罩的有限笔画位移 |
| `rdSegment()` | 距线段 5ε 到 10ε 平滑衰减，10ε 以外跳过 |
| `rdLine1DS()` | 无限笔画分段近似（独立路径） |
| `rdNonpareil()`、`rdGelGit()`、`rdTriWave()` | 周期图案和复合 RDF |
| 完整库中的 `rdSegmentM()` | Maxwell/Newton 对照，具体插入/移除与奇异性补丁以源码为准 |

### P1：速度核复现

设相对坐标 r = p-c，R = ||r||，半径 ε>0。理论核定义：

$$
f(R)=1-\frac{R}{\sqrt{R^2+\varepsilon^2}},\quad
f'(R)=-\frac{\varepsilon^2}{(R^2+\varepsilon^2)^{3/2}}.
$$

$$
K_\varepsilon(r)=[f(R)+Rf'(R)]I-\frac{f'(R)}{R}rr^T,\quad K_\varepsilon(0)=I.
$$

速度 `u = Kε(r) @ U`。实现三种明确区分的路径：

- `official_f32`：忠实复制官方表达式及绝对坐标 guard，包括浮点运算顺序能保留的部分；不得优化。
- `official_f64_port`：相同表达式与 guard 的 float64 移植，用于代码对照。
- `ideal_f64`：独立数学表达式及中心连续极限，供物理参考解使用；必要时稳定化消减误差。此处不要使用候选求解器代码。

注意：官方 `1e-20` 是对 R² 的绝对数值保护，归一化之后不能不加说明地沿用相同阈值。理论无量纲化、官方 guard 和 float32 精度在极端中心/尺度可能不同；分别报告而不是把差异都归咎于积分器。

测试：中心极限、旋转协变 `K(Qr)=Q K(r) Q^T`、镜像、径向/切向特征值、远场 O(R^-2) 衰减、在可微区域数值散度、不同 ε 下的尺度关系、无 NaN/Inf。比较官方 GPU 与忠实 CPU 移植，不要求跨平台 bitwise 一致。原点不是处处光滑点，不能用其有限差分误差断言连续散度失效。

### P2：有限笔画求解器及独立参考解

**Official Baseline (B0)：** 原始 float32 Adaptive Midpoint，步长 `min(distLeft, 0.10*max(eps,R))`。用未经修改的官方 shader 编译执行，并建立忠实 CPU 移植。记下每点步数、速度核求值次数、数值异常。

**B1：** 相同积分器的 float64 移植，分析浮点与积分误差。

**B2：** 独立 float64 DOP853 求解相同正则化理论速度场。另建立使用官方 guard 的 float64 ODE 参考路径，对极端近中心及尺度测试作诊断。DOP853 默认初始容差建议 `rtol=1e-10, atol=1e-12`（归一化坐标）；对代表点使用 `rtol=1e-12, atol=1e-14` 再计算并限制最大步长，检查收敛性。参考解不能使用 B0 或任何 candidate 的输出代替。按需用 mpmath 高精度、独立积分/解析轴线解交叉验证；参考不确定性过大时必须标识 `reference_unresolved`，不能当作成功或静默删除。

**B3：** 官方完整库 Maxwell Newton 求解器，作为相关但不同物理模型的技术对照。优先运行官方演示；若环境允许，离线复现其 `rdSegmentM()` 以及奇异性补丁开关。它不是 B2 的替代物，不用 B3 与 B0 的差异来计算正则化 ODE 的求解误差。

**核心接口：** `reverse_drift(p, eps, a, b, method, masked)` 返回位移 d，应用方式为 `p + d`；`advect_body(q0, ell, method)` 返回标准化笔刷参考系的最终坐标 q1。定义精确前向/反向路径、记录原始输入并对同一 canonical 坐标测试。全局坐标转换见第 4 节。

官方默认积分器 CPU/GPU 结果比较要在相同精度和相同输入量化下进行。对正常数值范围，初始移植一致性诊断门槛建议归一化 P99 ≤ 1e-4、最大 ≤ 1e-3；这些是复现检查建议而非论文给出的误差。若硬件舍入/近轴条件导致超出，必须定位并在 P5 冻结前用对照实验确定原因；不得仅因误差较大而修改官方源码。异常范围和基线失败须独立报告。

### P3：RDF 与多笔画复合

未遮罩映射：`G(p) = p + d_unmasked(p)`。

官方遮罩（固定）：

$$
d_s=\operatorname{dist}(p,[a,b]),\quad m=1-\operatorname{smoothstep}(5\varepsilon,10\varepsilon,d_s),\quad G_m(p)=p+m(p)d(p).
$$

严格验证距离边界 5ε、10ε、端点、内外区域；相同遮罩用于 B0 和 candidate，参考遮罩版定义为对 B2 的位移乘完全相同的 m，而不是将速度场截断后积分。

零长度笔画：理论映射为恒等；官方内部积分器有近零长度保护，但外层 `sdSegment` 可能先计算零分母。测试并记录实际官方行为。若需要应用层安全 wrapper，统一用于 baseline 和 candidate、单独记录，不能默默改变原代码并声称完全一致。非法半径/非有限输入由统一接口拒绝，不将其混入有效输入的性能统计。

复现无限笔画分段近似 `rdLine1DS()`、周期 comb、Gel-Git、TriWave；记录近场正则化和分段条件。它们是复现对象，不是本轮 solver 优化对象。无限笔画的 Maxwell 漂移与有限笔画正则化 ODE 不能直接混作同一真值。

复合必须从最后一个笔画逆序执行，且每次更新查询坐标。做以下验证：

- 单笔画正向与反向（无遮挡）；相反操作顺序产生不同结果；
- 平行无限剪切映射的可交换性与面积保持；
- 有限笔画拆分/连续拼接（无遮罩、同半径同方向）；
- 不同位置、半径与角度下的旋转、平移和尺度测试；
- 加遮罩时不要求严格互逆/半群，需记录其物理偏差。

### P4：视觉复现

至少建立以下固定 scene。能取得官方 Shader 源码及参数时优先复现原场景；无法取得时用官方库构造可重复的替代场景，明确标注。固定 camera/domain、颜色函数、stroke 参数、顺序、采样序列、分辨率与色彩空间，原始坐标输出也应保存（如 `.npz` / float buffer）。

| 场景 | 内容 | 目的 |
|---|---|---|
| S0 | 单笔画 + 规则网格/二值颜色边界 | 数值错误、尖点、方向 |
| S1 | 两条及多条交叉有限笔画 | 逆序复合、边界误差 |
| S2 | Nonpareil + Gel-Git | 无限笔画基线与周期函数 |
| S3 | TriWave + Birdwing（官方参数优先） | 复杂有限/混合笔画图案 |
| S4 | 固定随机种子的 20/100 条局部有限笔画 | 多操作误差累积 |
| S5 | 同一场景的局部缩放，高频边界 | 分辨率独立与采样影响 |

日常渲染：256×256，1 spp；标准：512×512，4 spp 或 16 spp；最终选 1080p、16 spp，并在 S0/S3 的代表性裁剪生成 64/256 spp 参考（固定采样点，检查收敛，必要时更高）。1 spp 的数值图像比较使用同一采样位置；不要比较不同 jitter 样本来评价求解器。

必须保存官方 baseline 图、候选图、坐标误差图、颜色差异图及场景配置。所有定量比较在相同后端/同一线性颜色约定下完成。可将 PNG 用于展示，计算指标优先用未量化浮点输出。

### P5：冻结实验框架（进入 Research 的门槛）

满足以下条件后冻结 `upstream`、`baseline`、`reference`、`bench`、固定场景、测试种子、误差阈值及计时协议，并保存 manifest/hash 和 Git tag/commit（例如 `replication-v1`）。

- 核、积分器、遮罩、逆向复合通过独立测试；参考解的容差收敛和不确定样本得到报告。
- 至少 S0/S1/S2/S3/S4 生成可重复输出，核实官方 demo 与可取得结果；未能精确匹配官方图案的原因写明。
- 标准 CPU 测试可一键执行；若 GPU 可用，官方 Shader 及 GPU 计时可执行。缺 GPU 时可以进入 `CPU-only exploratory research`，但不能通过 GPU 性能或完整复现验收。
- B0/B1/B2 的精度数据与遮罩分解、主要场景结果保存在 `outputs/baseline/`；B3 单独报告。
- `docs/replication_report.md` 明确每项 `PASS / PARTIAL / BLOCKED / FAIL`。核心数学参考解或忠实基线若失败，不得继续候选优化，先修复。环境性阻塞可以在严格限定范围内继续，不能宣布完整复现。

## 4. 第一轮研究的数学定义（必须先验证）

### 4.1 标准化及逆向位移公式

对原笔画 a→b，RDF 从 b 向 a 反向运动。令

$$
L=\|a-b\|,\qquad e=(a-b)/L,\qquad Q=[e,\operatorname{rot90}(e)],\qquad \ell=L/\varepsilon.
$$

其中 Q 是正交旋转矩阵，第一列沿逆向笔刷运动方向。标准化的初始相对位置与运动方程：

$$
q_0=Q^T(p-b)/\varepsilon,\qquad
\dot q=[K_1(q)-I]e_x,\quad s\in[0,\ell].
$$

`q=(x,y)` 为随笔刷移动的坐标；求解器返回 `q1`。世界坐标最终点及 RDF：

$$
p_{\rm new}=a+\varepsilon Qq_1,\qquad d=\varepsilon Q(q_1-q_0+\ell e_x).
$$

必须用实际点 `p=b`（相对中心静止，d=a-b）及 `L=0`（d=0）验证符号；用远处点检验 d 趋于零。对远场避免在 float32 中计算两个大数之差造成消减；可以同时累计世界坐标漂移，或采用稳定的时间延迟表示，但结果仍须对应同一方程。全局坐标的大平移超出 float32 分辨率时，应报告输入量化限制，并将量化后的输入同时交给参考解与候选。

### 4.2 正则化流函数与流线不变量

无量纲条件下，R=√(x²+y²)。世界系流函数 `ψ=y f(R)`，其中 `f(R)=1-R/√(R²+1)`。笔刷坐标系的流函数为

$$
\psi_b(x,y)=-\frac{yR}{\sqrt{1+R^2}}=-h(x,y),\quad h=\frac{yR}{\sqrt{1+R^2}}.
$$

于是 `xdot=-h_y`，`ydot=h_x`，在非奇异区域 `dh/ds=0`。验证应使用独立的 2D 参考解；不能以 candidate 本身强制 h 不变作为唯一正确性证明。该不变量针对恒定半径和直线恒向运动，不直接适用于任意曲线/变半径运动。

令 z=y²，则

$$
z^2+(x^2-h^2)z-h^2(x^2+1)=0,
$$

$$
z=\tfrac12\left[h^2-x^2+\sqrt{(x^2+h^2)^2+4h^2}\right],\qquad y=\operatorname{sgn}(h)\sqrt z.
$$

为避免消减，当 x²≥h² 且 h≠0，可使用等价形式：

$$
z=\frac{2h^2(x^2+1)}{\sqrt{(x^2+h^2)^2+4h^2}+x^2-h^2}.
$$

评估 `hypot`、尺度化、避免 h² 下溢等稳定实现；对极小 h 单独做压力测试，不得简单夹紧 h 或把非零 h 强行变成轴线而不测误差。

### 4.3 一维求解和时间坐标

对 h≠0，定义

$$
V(x,h)=h_y=\frac{R}{\sqrt{1+R^2}}+\frac{y(x,h)^2}{R(1+R^2)^{3/2}}>0.
$$

$$
\dot x=-V(x,h),\qquad T(x,h)=\int_0^x\frac{d\xi}{V(\xi,h)}.
$$

`T` 对 x 严格单调；固定 h 时关于 x 为奇函数。由 `dT/ds=-1` 得

$$
x_1=T_h^{-1}(T(x_0,h)-\ell),\quad y_1=y(x_1,h).
$$

参考方案用独立高精度求积与 bracketed root solve（如 Brent），不是速度候选的最终实现。也可直接求根 `∫_{x1}^{x0} dξ/V(ξ,h)=ell` 来避免两个大 T 值之差，并在近轴/过零时分段积分。

可探索远场时间延迟 `D=T-x`：

$$
x_1-x_0+\ell=D(x_0,h)-D(x_1,h).
$$

这有助于稳定计算小漂移，但 `D' = 1/V-1` 也需要稳定的浮点表达。先以数值测试验证。

**轴线必须单独处理。** h=0 时 y=0；x=0 为随笔刷移动的固定点；x>0 渐近趋向 0，不能在有限精确时间内穿越中心；x<0 向负方向运动。令 z=|x|>0：

$$
A(z)=\sqrt{1+z^2}-\operatorname{asinh}(1/z),\qquad A'(z)=\frac{\sqrt{1+z^2}}{z}.
$$

x>0 时 `A(z1)=A(z0)-ell`，x<0 时 `A(z1)=A(z0)+ell`。用带括区间的求根或对 log(z) 求解，并验证下溢、极长笔画、中心点。不要用 `T=∫_0^x` 在 h=0 直接积分。若近轴非零 h 使用回退，记录触发条件、回退耗时和最坏误差。以上轴线结论针对理论核；官方 guard 可能改变极微小区域的行为，应分开验证。

### 4.4 面积守恒与近似坐标的关键关系

对 h≠0，定义 `A(x,y)=(T(x,h(x,y)),h(x,y))`。由于 `T_x|h=1/h_y`，

$$
\det J_A=(\partial_x T|_h)h_y=1.
$$

精确 body-frame 流动为 `F_ell=A^{-1}∘S_ell∘A`，其中 `S_ell(T,h)=(T-ell,h)`。因此在正则区域，精确流动保持面积、h 与半群结构。世界坐标的旋转与平移不改变面积比例。

**普通近似 T 不会自动严格保持面积。** 若以同一个可微且严格单调的近似 `T̃` 构造 `Ã`，并精确/一致地使用其逆，则设

$$
j(q)=\det J_{\widetilde A}=V(x,h)\,\partial_x\widetilde T(x,h),\qquad
\det J_{\widetilde F}(q_0)=\frac{j(q_0)}{j(q_1)}.
$$

若在整个轨迹有效域内能证明 `|j-1|≤δ<1`，则 `|det J_F̃-1|≤2δ/(1-δ)`。这为近似函数的导数误差提供了有解释力的研究目标。离散采样只能得到经验性界，不能当作严格全域证明；有限精度、求根残差和分段接缝也会产生额外误差。不可逆的插值、单独拟合的 inverse、非连续拼接均需要单独检查。

### 4.5 遮罩误差分解

$$
G_m(p)=p+m(p)d(p),\qquad J_{G_m}=I+mJ_d+d(\nabla m)^T.
$$

一般不能保证 `det J_Gm=1`，不仅新增梯度项，位移线性混合本身也不保证面积保持。用四组配对实验分离误差：

- B2 theoretical unmasked：理想模型与参考数值/差分误差底噪；
- B0 unmasked：官方积分误差和浮点误差；
- B2 masked：相同高精度位移上的官方遮罩效应；
- B0 masked：实际发布算法总误差。

在同一位置逐点比较，绝对值/分位数的差不等于可线性相加的物理误差。报告 `det J`、逆向误差、区域面积、误差空间位置，分别测定 5ε–10ε 过渡环。对 candidate 也做同样区分。

## 5. Benchmark：数据、场景和测量协议

### 5.1 固定输入与分层测试

不需要真实数据集；全部由固定几何和随机种子生成，并保存实际输入数组、dtype、group、case ID 与哈希。先在 P5 固定配置，之后不得随着 candidate 修改样本或阈值。使用独立 RNG 流：development 20261203，validation 20261204，held-out 20261205（建议初始值，最终写入配置）。Held-out 在选定最终候选后执行一次正式评价；本地 agent 有文件访问能力，因此它是流程隔离而非真正盲测，不得在观察 held-out 后继续调参并把同一集合称为独立测试。

首先使用无量纲 canonical 输入：`eps=1, b=(0,0), a=(ell,0)`；原始笔画 a→b，逆向笔刷沿 +X 方向移动。标准长度比：`ell ∈ {0.1, 1, 2, 5, 10, 20, 50, 100}`，另测试零长度及压力案例 `ell ∈ {200, 500}`。不把零长度 identity 或极端长笔画与常规速度统计混在一起。每个长度至少包含所有相关组，不能让近场困难样本被大量远场零位移掩盖。

| Group | 构造方式 | 测试目的 |
|---|---|---|
| G0：常规近场 | x 均匀覆盖 [-2,ell+2]，y 位于 [-2,2]；按种子取点并分层 | 活跃笔画、常规精度 |
| G1：中心与端点 | 围绕 b、a 和路径中心采样半径 `10^-8` 到 2 的环，含精确中心与端点 | 尖点、输入舍入、极近场 |
| G2：轴线与近轴 | x 在笔刷前后、路径内外，y=0 及 ±10^k，k=-8,-7,...,-1,0；独立压力组延伸至更小 h | 时间奇异性、跨零与强拉伸 |
| G3：遮罩过渡 | 点到线段距离 4.9、5、5.1、6、7.5、9.9、10、10.1ε，直边与端帽都测试 | 局部化误差与分支一致性 |
| G4：远场 | 线段距离从 10 到 100ε，测试无遮罩和带遮罩两种模式 | 消减误差、快速跳过 |
| G5：变换与尺度 | 旋转角 0、π/7、π/2、π 等，半径 `10^-3, 1, 10^3`，适度平移及大平移压力组 | 坐标协变性与 float32 量化 |
| G6：复合 | 相同方向拆分，反向撤销，20/100 次交叉随机笔画、周期图案 | 半群、误差累积、图像质量 |

推荐实际工作量（P5 冻结前可按机器调整）：

- smoke：128–512 点，包含每个核心边界案例；运行每次提交前必测。
- quick：约 2,048–4,096 个分层单笔画样本 + 一个 256² 图像/裁剪；预先缓存参考值。仅必要子集计算 Jacobian，保证日常反馈快速。
- standard：每个长度和关键组约 256–512 个样本，总量约 10,000–30,000；额外固定 Jacobian / reversibility / composition 子集；S0–S4 的标准图像。
- held-out：独立种子、未用于调参的中间长度（如 0.3、3、7、15、35、75）及新位置；规模至少与 standard 相近或说明预算限制。额外独立压力测试长笔画和极近轴。
- GPU 性能：2^16、2^18、2^20 个样本的 batch，避免因数据量太小只测到 launch overhead；不足时按实测调整。包含 100% active、长短笔画混合、遮罩内外混合、空间有序和随机打乱五种工作负载。reference 只需对对应精度子集计算，不必对上百万样本逐点跑 SciPy。

参考计算较慢时可并行、离线缓存和分片，但不能减少困难样本以取得更好数据。每组记录数量、参考收敛数、异常数；异常或未完成案例始终在最终报告中可见。

### 5.2 正确性指标

对每个有效样本，使用相同输入量化后的坐标（GPU float32 对照必须保证输入一致），比较同一物理模型和同一遮罩设置。

**位置误差（主要精度指标）：**

$$
e_p=\frac{\|d_{\rm candidate}-d_{\rm reference}\|_2}{\varepsilon}.
$$

位移和最终坐标分别保存，优先直接比较位移以避免世界坐标大数相减。所有组记录 mean、RMSE、median、P95、P99、max，另输出 worst-case 输入和错误类型。另记录远场小漂移的绝对误差、带 floor 的相对误差，防止整体位移精度掩盖小量消减误差。

**流线误差（无遮罩）：**

$$
e_h=|h(q_1)-h(q_0)|.
$$

报告绝对误差及带固定数值 floor 的相对误差；强制保持 h 并不等于时间推进正确，因此必须同时比较独立的 2D reference。

**面积误差：**

$$
e_A=|\det J_G-1|.
$$

在固定采样子集测量 `det J_G`。用中心有限差分，固定归一化差分步长扫描（建议 float64：10^-3、10^-4、10^-5；float32：10^-2、3×10^-3、10^-3），报告差分收敛区间；所有候选使用同样的差分评估，不允许候选提供未经独立核验的 Jacobian 来给自己评分。对于可用解析导数/变分方程的实现，额外对照。极强拉伸与尖点附近应标明有限差分是否可靠；不把不收敛的估计当作严格守恒证明。报告 mean、P95、P99、max、`det <= 0` 的比例及有效样本数；对小多边形/网格单元可再做实际面积诊断，但需检查边界细分误差和自交。

**正反向误差：**

$$
e_{rev}=\|G_{b\to a}(G_{a\to b}(p))-p\|/\varepsilon.
$$

这里 `G_a→b` 是原笔画 a→b 的 RDF 映射，第二次交换端点。无遮罩可用精确映射的互逆性质；遮罩版只评价实际偏差，不要求严格为零。

**半群误差（无遮罩，同方向/同半径）：**

$$
e_{sg}=\|F_{\ell_1+\ell_2}(q)-F_{\ell_2}(F_{\ell_1}(q))\|.
$$

使用 body-frame 坐标；若在世界坐标测试，第二段必须接续第一段的真实终点，且按正确顺序复合。可使用负时间检验互逆，但正常 `reverse_drift` 接口使用非负长度与旋转方向。

**异常与连续性：** NaN、Inf、超出迭代上限、root bracket 失败、LUT 越界、fallback 次数、负 Jacobian、近轴误分类、分段接缝不连续和重复运行不一致。任何已知输入都不得静默跳过；对 fallback 必须测端到端成本和误差。

### 5.3 图像指标

同一采样序列、相同 spp、颜色函数、域、笔画参数和执行顺序，分别生成：

- 流动映射场误差（每像素输出连续坐标/位移）；
- 图像线性 RGB MAE、RMSE、PSNR（固定 dynamic range=1 时）、SSIM（记录实现及参数）；
- 二值边界的颜色分类错误率、对称边界距离（固定阈值和距离变换定义）；
- 最大放大场景的局部裁剪、差异热图；
- S4 长序列输出与参考的累积差异；
- 1 spp / 4 spp / 16 spp 的端到端时间及固定 spp 的质量。高 spp 参考用于采样质量诊断，不将采样误差混入同样本 solver 精度。

若逐像素 DOP853 渲染太慢，先缓存 S0/S1 的高精度坐标与 S3/S4 的代表性裁剪；可使用经过 B2 对照和收敛验证的 float64 高精度渲染器生成其余参考，必须标注参考来源与验证范围。不能使用待评估候选自己生成 ground truth。

### 5.4 性能协议

CPU：比较同一编译后端、dtype、线程数和内存布局；不得将 Python 循环 baseline 与 Numba/C++ candidate 的差距声称为数学算法加速。分别报告算法加速和工程加速。GPU：使用同一 GPU、后端、workgroup/dispatch、输入顺序、输出格式、相同编译设置与有效工作量；计时不含编译、CPU→GPU 上传、GPU→CPU 读回，另测这些成本及渲染端到端时间。GPU timing 优先设备时间戳/elapsed query，等待任务完成后读取；若仅有同步 wall-clock，清楚标注其含义；禁止用未同步 dispatch 时间当 GPU 时间。

默认 warmup 5 次，正式运行 15 次（耗时极短的 dispatch 可批量重复）；记录 median、P10/P90、IQR、吞吐量、baseline/candidate 交替运行结果，检测热降频和系统负载。若波动大，增加重复次数并报告。固定编译选项和时钟策略（不要求修改系统硬件设置）。需要实际消费或校验输出，避免 GPU/编译器消除无效计算。

记录：执行时间，samples/s，平均/P95 最大循环迭代数，核求值次数、特殊函数和 root 迭代次数（可用独立 profiling build，不能把 instrumented time 与非 instrumented time 混用），LUT 内存、预计算时间、回退比例与其时间。若有可靠 profiler，再测 warp divergence、寄存器占用和带宽；无工具就报告不可测。

性能比较至少包含：

1. 默认 B0 与候选的实际时间差（baseline α=0.1）；
2. 相同位置误差目标下，候选与调参后的最强 midpoint/RK 基线比较；
3. 单一活跃笔画、不同比例长笔画、遮罩有效工作量混合及真实复合场景；
4. LUT/系数拟合的离线成本、在线成本及摊销交点。若 `T_base > T_cand`，估算 `N_break_even=T_precompute/(T_base−T_cand)`，注意时间单位与每批样本数一致。缓存方法若无法摊销，不能只宣传在线加速。

## 6. R0–R5：第一轮候选研究任务

### R0：建立瓶颈与误差画像（不改算法）

| ID | 实验 | 预期产出 |
|---|---|---|
| R0-01 | B0 float32 / B1 float64 / B2 reference（无遮罩） | 按长度、组别分解浮点与积分偏差 |
| R0-02 | B0 与 B2 在遮罩开关下配对测试 | 5ε–10ε 区域的面积与可逆性误差 |
| R0-03 | 测量每点步数与运行时间 | 确认长笔画、中心、近轴是否是瓶颈 |
| R0-04 | 原始 α 扫描 | 建立强 midpoint 的时间–误差曲线 |
| R0-05 | h 不变量、轴线解析关系与 2D reference 核对 | 确认理论与实现的对应 |

必须回答：原算法的主要瓶颈是核评估、过多步骤、线程分歧，还是其它因素？哪些分组中偏差主要来自遮罩而非积分？参考解在哪些极端样本不可靠？如果 R0 无法测出预期瓶颈，不要假设存在；根据实测更新候选排序，保留原始假设及证据。

### R1：改进积分器（先做强基线）

研究假设 H1：核评估/步数的权衡比默认固定 α 有更多可优化空间。首先实现不改变连续速度核的基础方法，并对参数扫掠。

| ID | 方法 | 初始实验配置 |
|---|---|---|
| R1-01 | Midpoint α 扫描（默认 B0 始终保留） | 0.025、0.05、0.1、0.2、0.3、0.5 |
| R1-02 | RK4（相同空间步长规则） | α=0.1、0.2、0.4、0.8；看高阶能否减少总成本 |
| R1-03 | Ralston 二阶 / 三阶 | 与 midpoint 在相同核评估数和误差下比较 |
| R1-04 | 嵌入式 RK23 或 step-doubling | 按局部误差调步长；GPU 线程分歧、重试成本必须计入 |
| R1-05 | 稳定的 canonical 相对坐标积分 | 不变换物理核，仅减少世界坐标消减/重复运算；同时保留忠实 B0 |
| R1-06 | 近场/远场不同步长或混合阶数 | 先验证进入近场前不会因大步长跨越高梯度区 |
| R1-07 | 轴线/中心专用求解与 fallback | 仅在可精确识别或明确误差控制的条件下触发 |

每一种算法先在 CPU 验证，再将表现最好的 2–3 个方案移植统一 GPU 后端。记录时间–误差 Pareto，而不仅是默认参数下的速度。不要默认高阶在 cusp 附近仍满足理论收敛阶；用实际数据验证。普通隐式 midpoint 可作为结构保持参考，但只有在预算允许时纳入，否则放 R4；固定步长和准确求解条件下的辛性不能直接推广到状态依赖步长。

阶段门槛：得到可重复的强基线，并明确是否存在常规积分器就能达到的提升。如果 R1 已实现明显加速，仍完成 R2 数学验证，不能仅据此声称有独立论文创新。

### R2：流线不变量与降维求解（核心数学实验）

研究假设 H2：利用守恒流线标签 h 可将二维 ODE 降维，并减少跨流线积分误差；其时间坐标可消除逐步推进对 ell 的直接依赖。

| ID | 实验 | 必须完成的验证 |
|---|---|---|
| R2-01 | 由 h 解析恢复 y(x,h) | 与原始 q 的 round-trip、稳定二次根、近轴与远场 |
| R2-02 | 一维 ODE `dx/ds=-V(x,h)` | 与独立 2D DOP853 一致；比较实际成本，不预设降维更快 |
| R2-03 | 高精度求积 + Brent 时间反演 | `T(x1,h)-T(x0,h)+ell≈0`；与 2D reference、R2-02 互相验证 |
| R2-04 | h=0 轴线解析积分与求根 | 正轴不越中心、负轴运动、中心固定，长笔画压力测试 |
| R2-05 | 原始 2D 积分后恢复流线（投影） | 比较 h 误差、位置误差、面积误差；投影不自动保证辛性 |
| R2-06 | 远场时间延迟 D=T−x 与稳定世界位移 | 量化小漂移消减误差，比较 f32/f64 |

R2-03 的目标是数学验证，不是直接比 GPU 性能。建议在有收敛参考的常规非轴线样本上，float64 实现的归一化位置 P99 ≤ 1e-7、max ≤ 1e-5，且与独立误差估计相符；这些是本项目初始目标，不是原论文指标。对难点应逐个确认，不能排除所有近轴样本来通过测试。若高精度 2D、1D、求积三者不一致，优先查符号、流线恢复、奇点、积分误差和官方 guard，不进入近似加速。

输出：`docs/derivation.md`（完整推导、适用条件与已知失败域）；`invariant_validation.npz`；各实现对比结果；轴线及非轴线回归单元测试。

### R3：快速时间坐标与反演（主攻在线性能）

研究假设 H3：相比直接拟合 3D flow map F(x,y,ell)，只近似 2D 时间函数 T(x,h) 或 D(x,h)，有机会以较小预计算/存储代价高效计算任意长度的轨迹。这里的“任意长度”是理论表示性质；近似实现只在经测试的有效域内保证误差，超域使用真实 fallback。

**R3-01：二维 LUT + 单调反演（第一个必须验证的候选）**

- 利用 T 关于 x 的奇对称和 h 的镜像对称；h 使用对数/分段采样，x 使用非均匀网格（近中心密、远场稀）。先从实际输入与 reference 轨迹统计确定 `|x|`、`|h|` 的覆盖域；输出端也必须在表的有效域，不仅检查输入端。
- 由 R2 的高精度求积独立生成 T 或 D 的系数/表值；积分误差与表格数据哈希写入 manifest。使用 64×64、128×128、256×256 等初始预算，报告真实显存字节数。
- 对固定 h 采用 x 方向严格单调分段线性插值；在邻近 h 行之间做同一权重的插值，并显式验证单调性与分段连续性。优先用相同近似 T 进行反演，禁止分别拟合 T 和 T^{-1} 却默认互逆。
- 通过二分定位 x 区间，再在线性区间内反演；若 GPU 二分成本过高，试粗索引、固定小迭代、共享 knot 结构。单调 cubic（如 PCHIP）可作为第二候选，必须复核 h 插值与逆的一致性。不得随意超域外推。
- `h=0`、极小 h、超域、root solve 失败采用记录过的可靠 fallback。先使用 R1 中最可靠的积分器；高精度 CPU 求解不能伪装成可直接 GPU 调用的 fallback。

**R3-02：分段函数近似**

对 T 或 D 按 h、x 区域分解。尝试 Chebyshev、多项式、B-spline 或低阶有理函数；根据 L3 的思想在尖锐区域自适应采样。建议先试多项式阶 3/5/7 或有理式 (3,3)/(5,3)，控制系数数量与指令成本；双变量近似可先逐 h 区间/切片构造，不直接假设一维 AAA 可以无修改处理二维域。拟合目标包括函数值、导数、对称性和分段边界；有理式必须验证定义域内分母不为零、无伪极点，单调性不能只靠少数采样点就宣称严格保证。

**R3-03：近场/远场/短笔画混合策略**

比较短笔画使用 R1、普通长笔画使用 T 反演、极近轴使用专用求解或可靠回退；尝试在无量纲变量下确定分区。任何分支阈值只使用 development/validation 数据确定。测试分支交界的输出连续性、GPU divergence 和最坏耗时；不能通过强制零漂移来取得加速，除非该结果本来来自官方遮罩或有明确误差界且符合固定物理误差门槛。

**R3-04：表示方式公平比较（预算允许）**

与直接三变量位移 LUT 或简单 2D/3D 插值做相同内存预算的对照；若内存或时间不足，明确记录未完成，不将低维表示的预期优势作为实测结果。

阶段产出：至少一个可执行的快速反演候选（或有充分证据说明失败）、在线时间、离线拟合时间、空间复杂度、不同长度和 h 的误差/回退率；最重要的是与调参后的 midpoint/RK 强基线比较。

### R4：结构保持与遮罩诊断

研究假设 H4：同一可逆流动坐标表示，若同时控制 `j=V ∂x T̃`，可以降低面积误差；相比后处理的守恒修正，基于表示的约束可能更稳定。

| ID | 实验 | 说明 |
|---|---|---|
| R4-01 | 对 R3-01/R3-02 测 `j` 及 det 比值关系 | 检查导数误差能否解释实际面积误差 |
| R4-02 | 拟合加入导数目标/正导数约束 | 比较普通 T 值拟合与导数约束拟合；可试分段正函数积分得到 T̃ |
| R4-03 | 同一 T̃ 反演 vs 独立 inverse 近似（可选） | 比较可逆性与半群误差，衡量求根残差影响 |
| R4-04 | 固定步长隐式中点（可选） | 保守结构对照，记录隐式迭代开销，不默认自适应步长仍为辛 |
| R4-05 | 官方遮罩配对复测 | B0/B2/最佳候选各自无遮罩与遮罩版；检查改进是否被遮罩误差淹没 |
| R4-06 | 20、100 次复合及往返 | 测结构误差累积、边界偏移、失败位置 |

如果 R3 无法形成可用 T 近似，则 R4-01/02 标记受阻，仍完成 R4-05/06，并对最佳积分器测试守恒/可逆性。不要为了得到 `det≈1` 而减少笔刷运动或改变物理核。空间遮罩导致的误差在此轮不能通过新紧支撑核消除；若它是主导误差，下一轮的研究建议应明确以 stream-function-level localization 为主线。精确面积守恒只有在数学证明的条件下才可以使用这个表述，实际 GPU 结果应写“测得误差为……”，而非“绝对守恒”。

### R5：综合比较、消融与最终报告

从 R1、R2、R3、R4 选出 Pareto 最优且通过正确性门槛的候选，优先保留简单、可解释的实现。不强制所有候选功能合并成一个复杂系统。

必须有的对照：

- Original B0（默认）、tuned midpoint、最佳标准 RK、最佳候选；B2 作为精度参考；B3 仅为不同物理模型的补充技术对照。
- Ablation：去掉流线不变量（回到相应 2D 基线）；去掉时间坐标近似（高精度求积或一维 ODE）；普通插值 vs 导数约束；启用/禁用遮罩；fallback 影响通过计数和时长分解（不得禁用必要 fallback 后宣称可用）；短笔画/长笔画、近轴/远场分组。
- 同一测试点、同一场景、同一 precision/后端下的速度–精度曲线，比较可逆性、面积误差、LUT 内存与预计算时间。
- 最终候选在独立 validation 和 held-out 上运行，并完成 stress test；如果 held-out 失败，结论标为失败/部分成功，而不是重新调参后仍宣称同一 held-out 是独立测试。

## 7. 自动接受规则与停止条件

采用约束优化而不是一个可以被钻空子的加权总分。研究任务主要优化 GPU 稳态执行时间（无可用 GPU 时以同后端 CPU 时间作为探索目标，不能声称 GPU 优化），在相同物理核和相同精度设置下比较。

### 7.1 在 P5 冻结容忍阈值

不预设原始算法已经达到任何精度。先使用 B0、B1、B2 测量组别基线、参考收敛不确定度、float32 量化与差分误差底噪。对每个核心指标 `M`（位置 mean/RMSE/P95/P99/max、面积 P95/P99、逆向 P95/P99 等）与每个关键组设阈值：

```text
limit[group, metric] = (1 + rho) * baseline[group, metric] + floor[group, metric]
```

默认 `rho=0.02`（容许 2% 的微小测量波动，不是任意降精度），max 指标须独立检查，参考不确定样本独立分组；floor 只用于实测数值/参考/差分底噪，由 P5 记录并冻结。示例起点：正常 f32 坐标归一化 floor 1e-6 至 1e-5；面积的 floor 依据固定差分收敛测试估计，不能套用位置阈值。不得在 candidate 出现后扩大 floor，不能把基线中的偶发异常作为允许新增异常的借口。

若某项指标因基线接近零或参考不可靠而不适合相对门槛，P5 需明确其独立绝对阈值、有效区域及不确定性报告方式。严格的几何结构性质不应凭不可靠的有限差分结果一票判定。正常区域不得新增 NaN/Inf、失败、明显折叠或轴线穿越。对所有基线既有异常列出清单并分析，不将其静默删除。

### 7.2 采用以下状态

- `PASS_CORRECTNESS`：通过有效输入、独立数值参考、位置与结构指标、场景输出和异常检查；遮罩/无遮罩各自比较。
- `KEEP_SPEED`：通过正确性，且 GPU（或明确 CPU-only）在主要预先定义工作负载的 median 至少改善 10%，并超过实测计时波动；关键工作负载无不可接受退化（默认 >5% 稳定退化需单独说明、通常不作为默认候选）。同时必须报告 tuned midpoint/RK 比较。
- `KEEP_PARETO`：虽未达到默认速度目标，但精度或守恒性显著改进且成本有合理权衡；保留为 Pareto 候选，不宣布更快。
- `REJECT`：不通过正确性、退化、成本不划算，或超出范围；保存日志与原因，恢复上一可用实现。
- `BLOCKED`：硬件/资料/参考解未满足，保留已完成测试，不能将其当作通过。

**研究级挑战目标（非验收承诺）：** 在相同误差下争取 1.5–2× 或更高的实际 GPU 加速，或在相近运行时间下获得一个数量级的面积/可逆性误差改善；最终还要优于强基线并在真实图案中体现收益。即使没有达到，也应记录负结果、Pareto 前沿与原因。不能通过放松其他约束强行达成挑战目标。

### 7.3 防止 autoresearch 指标投机

候选只能修改自身算法、必要的候选 Shader 与其专有配置/拟合脚本；`baseline`、`reference`、输入集、held-out、场景参数、计时器、接受规则、预置 fallback 评价逻辑及官方代码冻结。若确实发现 benchmark bug，暂停搜索，独立记录修复理由，重新评估全部相关 baseline 与候选，生成新版本 hash；旧结果仍保留。禁止直接硬编码测试点的答案、利用 case ID 决定输出、读取 reference 文件作为在线求解结果、跳过困难点、按特定测试集尺寸作弊或伪造性能。基于独立函数采样构造的通用 LUT/系数允许，但必须记录训练域、离线成本、未见输入验证与泛化边界。

## 8. Autoresearch 执行循环（交给 Codex 的实际工作规则）

每轮只验证一个主要假设或可解释的修改。不要同时更换算法、遮罩、采样与性能测量方式。候选通过 quick 之前不进入 GPU 完整评估；失败也必须留记录。先测强基线，再做结构利用；不在文献调研中无限扩张范围。

```text
完成 P0–P5 / 冻结基线
运行 R0，选择实验假设
for trial in research_budget:
    1. 在 hypotheses.md 写本轮假设、预期收益、风险、对照
    2. 修改 candidate，保留 diff / Git commit 或 patch
    3. 运行单元测试与 smoke
    4. 运行 quick correctness + 性能测试
    5. 若通过或存在有意义的 Pareto 改善，运行 standard / GPU
    6. 依据固定接受规则决定 KEEP_SPEED / KEEP_PARETO / REJECT / BLOCKED
    7. 在 results.tsv、runs/<id>/metrics.json、failures.md 记录真实结果
    8. 保留通过版本；失败后恢复候选代码而不是删除失败记录
    9. 根据已有证据选择下一条实验假设
完成 R5、held-out、stress、总结与可复现说明
```

建议 24 次候选实验分配：R1 约 8 次（参数 sweep 可作为一组完整实验，所有子结果保留），R2 约 6 次，R3 约 6 次，R4 约 4 次。R0 和 R5 是必做的诊断/验收，不因优化预算耗尽而省略；根据中间证据可以在研究分支间转移预算，但记录理由。不必机械执行所有可选实验。若连续 3 次没有改进，先检查瓶颈、模型或假设，再换一条研究路线。若关键实验受阻，完成其他独立部分并报告，不能无上限地自动迭代或编造结果。

`experiments/results.tsv` 至少包含这些字段（一条候选配置对应一条记录；各组详细数据保存 JSON/CSV）：

```text
run_id  timestamp  stage  experiment_id  git_sha  upstream_sha  benchmark_sha  hypothesis  method  parameters  backend  dtype  suite  workload  n_samples  n_reference_unresolved  time_ms_median  time_ms_p90  baseline_time_ms  speedup  epos_mean  epos_p95  epos_p99  epos_max  area_p95  area_p99  reverse_p99  invariant_p99  invalid_count  fallback_count  precompute_s  lut_bytes  image_psnr  status  evidence_path  notes
```

不适用或未测量的数值使用 `NA`；不得用 0 代替未测量，CPU 数据不能标为 GPU。各条 run 还必须保存实际命令、运行日志、错误栈、计时样本、参数文件、完整分组统计、输出路径。预计算/编译/渲染/内核计时分别报告。采用 TSV 时避免 hypothesis/notes 中未转义的制表符或换行。

Git 管理：保留原有工作树和用户修改；在独立研究分支或已有授权目录内工作，每个被保留的候选可追溯至 commit。失败实验至少保存 patch 或可重现参数，不能为回退而执行破坏性重置用户代码。

## 9. 交付物清单（本轮结束时必须具备）

| 文件 / 路径 | 必须包含 |
|---|---|
| `README.md` | 从零复现实验的真实命令、环境依赖、GPU 探测及已知限制 |
| `AGENTS.md` | 不可修改的文件、实验规则、权限边界 |
| `docs/source_audit.md` | upstream SHA、关键函数、源码保护与调用逻辑 |
| `docs/literature.md` | 已读文献、真实 URL/DOI、方法区别、潜在相关工作与创新性风险 |
| `docs/derivation.md` | h、时间坐标、轴线、面积比值、推导验证和适用条件 |
| `docs/replication_report.md` | P0–P5 逐项状态、官方图案匹配及环境阻塞 |
| `configs/benchmark.yaml` + manifest | 固定样本、阈值、随机种子、文件哈希、计时设置 |
| `mixwell/`、`shaders/`、`tests/` | 可执行基线、独立参考解、候选、单元测试与 CLI |
| `experiments/results.tsv`、`runs/` | 每轮实际结果、失败与候选参数、可追溯 Git 记录 |
| `outputs/baseline/`、`outputs/best/` | 基线与最优候选的图像、float 坐标场、差异图和指标 |
| `outputs/figures/` | 速度–误差 Pareto、按长度/分组的误差与耗时、守恒诊断、图像对照 |
| `docs/research_report.md` | 研究结论、负结果、消融、局限和下一轮建议 |

最终研究报告必须包含可验证的表格（禁止预填假数据）：

| Method | Model | Precision | Backend | Mask | GPU median ms / CPU ms | Speedup vs B0 | P99 position | P99 area | P99 reverse | Invalid | Precompute | Memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Official B0 | regularized | f32 | 实测 | 固定 | NA | NA | NA | NA | NA | NA | NA | NA |
| Tuned midpoint | regularized | 同精度 | 实测 | 固定 | NA | NA | NA | NA | NA | NA | NA | NA |
| Best standard RK | regularized | 同精度 | 实测 | 固定 | NA | NA | NA | NA | NA | NA | NA | NA |
| Best candidate | regularized | 同精度 | 实测 | 固定 | NA | NA | NA | NA | NA | NA | NA | NA |

实际报告还要补充分组、无遮罩/遮罩、时间–误差 Pareto 与 held-out 数据。B2 参考解和经典 Maxwell Newton 单独列表，不混入同模型速度排名；如有 CPU 与 GPU 两类结果，分别成表。所有 NA 根据实测填入，未测量仍保留 NA 与原因。

## 10. 最终必须回答的研究问题

1. 原论文哪些内容已经复现？哪些未复现，原因是什么？
2. 默认 Adaptive Midpoint 的性能瓶颈是否真的来自长笔画、中心或近轴？不同场景的实测证据是什么？
3. 在相同数值误差下，普通 RK/步长调优能达到什么程度？是否足以解释所有收益？
4. 推导的正则化流线不变量和时间坐标是否通过独立参考解验证？极端情况如何处理？
5. 降维后是否真正提高性能，还是只将计算从核评估转移到平方根、求积、查表和求根？
6. 快速 T 表示能否保持单调、互逆、半群性质及合理面积误差？误差来自哪里？
7. 近轴、长笔画、远场和超域情况下的失败率及 fallback 成本是什么？
8. 原始局部遮罩对面积和可逆性的影响有多大？它是否淹没积分器改进？
9. 最优方法对真实 Birdwing/复合图案是否有端到端收益？预计算成本是否值得？
10. 是否有充分证据支持继续投入快速结构保持流动坐标？若没有，下一轮应转向紧支撑无散度核、其它积分器，还是停止该方向？

## 11. 第二轮分支选择（本轮只给出建议，不实施）

依据证据决策：

- 若快速时间坐标在同精度下显著优于强基线，且结构误差可控：第二轮主攻具有误差界/单调性保证的结构保持逼近，并研究更强的 GPU 表示和泛化。
- 若 R1 的普通积分器已足够快、T 坐标近轴成本或 LUT 开销过高：保留负结果，考虑更专门的半解析近似或将贡献转向保守局部化，不继续无目的调参。
- 若遮罩误差主导：第二轮研究在流函数层面构造紧支撑无散度笔刷，并与本轮最优求解器联合；清楚地把新物理模型和原模型加速分开。
- 若单笔画加速对整体渲染收益不大：根据 profile 选择长序列有序索引、映射缓存或自适应采样作为后续独立研究。

本任务的成功不等于必须得到正面结果，而是建立一个可重复、可解释、不会混淆模型误差与计算误差的研究系统，并通过真实实验判定候选方向是否值得继续。

**立即开始：** 先检查当前仓库和硬件，执行 P0，写 `docs/source_audit.md`，建立 P1/P2 测试；完成 P0–P5 后自动进入 R0–R5。在当前执行环境尽可能完成任务并提交实际结果，不要只输出计划。如果遇到无法解决的依赖、论文访问或 GPU 限制，标注受阻范围并继续不受影响的实验；如果核心参考解或忠实 baseline 不成立，则停止性能搜索并报告修复需求。
