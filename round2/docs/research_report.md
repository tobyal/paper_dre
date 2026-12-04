# 第二轮研究报告：紧支撑与守恒流体笔刷

## 摘要与结论

本轮在独立 `research/round2` 分支完成有界研究，首轮冻结产物保持不变。
新连续核由流函数构造，具有严格有限支撑和连续流的面积保持性质；
这些性质不等于 float32 离散映射的严格守恒。简单五次核是有效基线，
Wendland 是已有 DFK 构造且中心行为显著不同。

同 Rc=10、R0=5，69 个预注册配置中选出的二阶 Bernstein 权重为
`[0.13437948281744821, 0.04548825115246455, 0.8201322660300873]`。独立验证的核心漂移误差相对 C1
降低 **10.651%**，负补偿能量降低
**1.510%**，
核心闭合边界长度比为 **0.999902**。
这是一项模型设计指标的有限 Pareto 改善，不是全局最优性证明，也不代表图像质量改善同样百分比。
**完整算法没有通过全部硬门槛**：Bernstein 方案在开发集恢复误差非劣门槛失败，
所有备选在支撑边界附近有极小的非零泄漏；严格零泄漏要求仍判失败。
E2 退出定位在六类 262144 点负载均慢于同模型朴素 RK4，1.5x 挑战失败。
各项接受/拒绝状态见 [决策审计](../experiments/decisions.json) 和
[失败记录](../experiments/failures.md)。

最终仅锁定简单 C1 为诊断回退，并未晋级为通过全部要求的新方法：
`{'family': 'quintic', 'rc': 10.0, 'r0': 5.0}`、RK4 alpha=.1、E2。局部开发/验证硬门槛：
**False**。一次新 heldout 的位置状态为
**REJECT_POSITION**，P99=0.577905，
max=5.71399（均除以 eps）。留出集完整局部门槛：
**False**。没有在 heldout 后改参数。
新方向下的近轴和停滞区域出现数量级更大的误差，故本轮不能交付一个
已验证可泛化的新求解器；下面的设计改善、连续证明均不抵消这个失败。
1000 次密集/近轴复合仍可有严重恢复误差，不能宣称全域、任意长度守恒或实时加速。

## 1. 继承、环境与协议

首轮 44 项冻结哈希通过，原测试 22 passed。B0/.2/.1 的继承 GPU P99
分别为 .0699504/.000206179/.0000149922，与首轮报告一致。
第二轮独立数学与精度测试为 15 passed。环境为 Python 3.10.12、
RTX A6000、EGL OpenGL 4.3，具体版本及共享负载见 environment.json。
所有下载走工作站转发到服务器 127.0.0.1:17891 的代理，没有系统安装。

开发/验证各 22528、新 heldout 24640 条，quick 2816；独立种子
202612041/42/43。按长度、11 个区域和半径报告，不只看 pooled P99。
参考读取与 GPU 相同的 float32 量化输入；输入量化误差另测。
先完成 C1/C3 pilot，再冻结数据、参考、标准与场景。候选搜索不超过
24 组主假设预算；69 配置是有限网格/Dirichlet 筛选，非无界优化。

框架修正全部保留：pilot 的 h 求根括区；正式搜索前补全 manifest v2；
有限位移积分漏后端 cap 的旧输出废弃；v3 用独立变分参考认定有限差分
可信域并重测所有晋级方法。C02 结构参考异常耗时后停止该已被设计目标
淘汰的分支，标为 UNRESOLVED，不把缺失当通过。
见 [修正记录](../experiments/framework_corrections.md)、
[独立反例](../experiments/geometry_v2_defect_evidence.json) 和 archive_v2/。

## 2. Guard、稳定算术与尺度

实数算术下 vg=beta v0，beta=R/sqrt(max(R²,g))，g=1e-20/eps²。
guard 内 div vg=-x/(sqrt(g)*sqrt(1+R²))，外部为零；保留非零点轨道但
改变计时、不可压缩性及尺度一致性。中心按 Lipschitz/弱散度处理，不指定经典 Jacobian。
公式通过原始矩阵表达式和独立导数核对。

body 直接求 1-f、世界漂移单独累计能去除数值消减；固定同一 RK4 的
世界更新实验在平移 1e6 时可产生约 .4–.6 的漂移误差，稳定 body 路径
约 1e-7。它不能恢复已经丢失的输入低位。GPU 次正规数探针结果为
`{'input_bits': 1, 'times_1_5_bits': 0, 'times_2_bits': 0, 'meaning': 'Smallest positive float32 subnormal; zero result indicates flushing for this operation/compiler, not a universal hardware claim.'}`，仅对该操作/编译路径有效。

guard_gpu.json 另外保存实际 GPU 的 A0 world midpoint、A1 两档 Body RK4、
stable guarded/ideal 消融，对相同量化输入分别比较 guarded 与 ideal 参考。
这不是把 guarded 结果的差异全部算作求解误差。

F04 在 heldout 前登记三种算术消融。组合方案保留 float32 内核，
只对坐标变换使用 float64，并补偿累计时间和漂移。已有旋转长笔画压力集
最大误差：4.41942e-05, 0.00765121, 5.13184e-05，
依次对应坐标双精度、仅补偿、组合。仅补偿仍受坐标消减/FMA 差异影响，
不能单独作为极端域修复。原始日志及 worst input 均保留。

## 3. 数学守恒、独立参考与补偿

psi=yf、h=y(1-f)、v=(-h_y,h_x)，紧支撑单调 f 给出无散度场。
精确流唯一、可逆且几乎处处面积保持；cusp 的经典导数在中心不适用。
有限支撑映射的零总位移是保测换元恒等式，不是新定理。
完整穿越 D(h)=∫(1/V-1)dx，dh=Vdy，故 ∫Ddh=∫∫u_x dxdy=0。
绝对可积性由有界紧支撑速度保证，轴线是零测集，不错误交换无限极限。
因此 M+=M-，固定负区宽度 W 时峰值≥M-/W、能量≥M-²/W。
完整推导与条件见 [derivation.md](derivation.md)。

独立参考是标量 float64 DOP853；cutoff 用不完全 beta 积分，不调用
候选 C++/GLSL。pilot 收紧容差的最大差异约 1.2e-10；轴线时间求积、
h 反演+QUADPACK 和解析变分方程独立交叉验证。
开发/验证的额外收紧检查覆盖每个模型每个 split 的 107 个分层点：

|kernel|split|n|max|
|---|---|---|---|
|quintic|development|107|2.833e-09|
|quintic|validation|107|4.80782e-10|
|wendland|development|107|2.69784e-10|
|wendland|validation|107|4.61497e-11|
|bernstein|development|107|2.40474e-08|
|bernstein|validation|107|1.76123e-09|

下表为加密到 512 个 h 节点、768 个 x 节点的实测：

|model|Mplus|Mminus|zero|negative_peak|negative_energy|
|---|---|---|---|---|---|
|quintic|2.30457|2.30457|3.47614e-08|0.262528|0.432851|
|wendland|15.7595|15.7595|5.50671e-14|1.94732|23.6627|
|bernstein|2.33262|2.33262|1.59615e-08|0.250269|0.426317|

正负面积使用同一积分，不把理论零值填作数据。C1 与 Bernstein 的残差随
加密收敛至约 1e-8；Wendland 的中心是二次停滞，补偿幅度大得多。
Wendland 参数中的 R0 不起作用，不能将其解释为保留原核的半径。
原理想无限漂移数值截到 |x|=1e5，余尾上界约 1.0000000001e-5，
与官方无限 RDF 的中心补丁不同，不能默认为相同无补丁精确解。

有限笔画的普通 512² 高斯网格仍漏掉近轴细丝，C1 的积分残差约 -.64，
不能称为零矩验证通过。改用 y=±10t^4、分段 x 求积、256 节点和更小
RK4 .0125 后得到下表；同时保存所有加密层级与独立 DOP853 探针。
旧的 18 级自适应边界未完全解析尖细结构，新结果明确记录停止原因。

|model|finite_zero_x|positive|negative|adaptive_stop|adaptive_length|adaptive_area_error|
|---|---|---|---|---|---|---|
|quintic|8.04856e-06|46.7933|46.7933|converged|74.9775|-1.20278e-06|
|wendland|2.34595e-07|315.859|315.859|converged|74.8863|-7.72867e-07|
|bernstein|2.73449e-06|47.4564|47.4564|converged|74.9577|-1.20318e-06|

有限积分原量纲为 eps³，完整穿越的 M+/M- 原量纲为 eps²；表中都使用
归一化坐标，不能把两种积分的数值直接比较。

## 4. 求解器、局部误差与结构

扫描 RK4 .05/.1/.2/.4。E0 是精确 capsule 恒等判定；E1 解析跳过外部
进入前的时间；E2 用 22 次 bracket/refine 定位数值试步的退出事件。
E2 的内部流与事件仍是数值近似，不能称整条笔画精确。最大 50000 步，
超限/无法推进返回显式失败。近轴没有与路径长度无关的成本保证。
固定步隐式 midpoint 只作一轮有界对照，最多 16 次迭代、有失败计数，
不把有限迭代或状态依赖步长称为严格辛映射。

标准验证集结果（面积仅指可靠子集；reverse 是全部 528 点）：

|kernel|E|P99|max|area_P99|trusted|reverse_P99|position_status|
|---|---|---|---|---|---|---|---|
|quintic|-1|3.73e-05|0.000120231|0.00324075|454/528|0.00314703|KEEP_ACCURACY_POSITION|
|quintic|2|3.67824e-05|0.00011985|0.00198436|454/528|0.00314703|KEEP_ACCURACY_POSITION|
|bernstein robust|-1|6.59982e-05|0.000132985|0.00324781|454/528|0.00141492|KEEP_ACCURACY_POSITION|
|bernstein robust|2|2.06813e-05|2.72867e-05|0.00206424|454/528|0.00147762|KEEP_ACCURACY_POSITION|
|bernstein|-1|6.74029e-05|0.000132924|0.00376085|454/528|0.00304836|KEEP_ACCURACY_POSITION|
|bernstein|2|3.74889e-05|0.000124124|0.00129365|454/528|0.00394261|KEEP_ACCURACY_POSITION|
|wendland|-1|6.04156e-05|0.000610824|0.00523573|453/528|0.0427789|REJECT_POSITION|
|wendland|2|6.47397e-05|0.000610824|0.00515496|454/528|0.0443955|REJECT_POSITION|

完整门槛逐项判定如下；位置通过不能掩盖恢复误差或支撑失败：

|kernel|passed|reasons|
|---|---|---|
|{"a": [0.13437948281744821, 0.04548825115246455, 0.8201322660300873], "compensated": true, "coordinates": "float64", "family": "bernstein", "r0": 5.0, "rc": 10.0}|False|["development:reverse", "development:support leakage", "validation:support leakage"]|
|{"a": [0.13437948281744821, 0.04548825115246455, 0.8201322660300873], "family": "bernstein", "r0": 5.0, "rc": 10.0}|False|["development:reverse", "development:support leakage", "validation:reverse", "validation:support leakage"]|
|{"family": "quintic", "r0": 5.0, "rc": 10.0}|False|["development:support leakage", "validation:support leakage"]|

组合 Bernstein 验证集边界外最大归一化位移约 1.12e-19，实际量级很小，
但按严格零标准判失败；没有事后加入容差。它仍在开发集恢复非劣门槛失败，
所以即使单独解释边界舍入，也不能将其改写成整体通过。
选定 C1 的验证集 h 不变量 P99=6.01608e-06，
semigroup P99=0.0867192。
固定步隐式 midpoint 的三档 quick 均未通过位置门槛，不据其局部面积值晋级：

|alpha|position_p99|status|fallback|seconds|
|---|---|---|---|---|
|0.05|0.0041197|REJECT_POSITION|0|0.00466613|
|0.1|0.0163452|REJECT_POSITION|0|0.00343489|
|0.2|0.0639502|REJECT_POSITION|0|0.00328384|

独立反例显示：即使高精度精确流的变分 det≈1，跨越尖点的粗有限差分
det 也可接近 0 或大于 6。v3 可信性由独立参考条件数、参考差分与变分
一致性、初始点与差分半径关系决定，再要求实际算法多尺度差分收敛。
连续 J 不代替实际离散 J；全部样本、排除样本、负 det 和条件数均保存。
这些数值证据不能证明全域单射，float32 量化也不可能给出实数域严格双射。

跨 mask 接缝的闭合边界，32768 点加密结果：

|method|relative_area_error|boundary_length|
|---|---|---|
|ideal|-3.28904e-12|18.8499|
|ideal_mask|-5.51346e-06|18.8507|
|quintic|-1.30021e-09|18.8642|
|wendland|-3.37345e-10|19.6103|
|bernstein|-1.2617e-09|18.8582|

此补充几何实验保持原先核心混合长度门槛不变。mask 的 Jacobian 包含
I+m J_d+d grad(m)^T，已与独立有限差分核对，未丢弃 mask 梯度项。

## 5. GPU 成本与应用性能

同 EGL context、预编译 shader、持久 buffer、5 次预热、15 次随机交替，
每次消费输出，测 65536/262144/1048576 样本。下表是 262144 样本：

|workload|C1_naive_ms|C1_E2_ms|C1_speedup|robust_speedup|
|---|---|---|---|---|
|active|0.569248|8.03706|0.0708279|0.0822209|
|mixed_lengths|3.56032|4.70669|0.756438|0.751447|
|compact_mixed|0.52832|4.54064|0.116354|0.136738|
|spatial_sorted|0.279488|3.49162|0.0800455|0.0898803|
|spatial_shuffled|0.525536|4.64688|0.113094|0.132001|
|near_axis|3.91712|9.7711|0.400888|0.404278|

六类负载的 C1 与 robust E2 均未达到 1.5x，且全都更慢。
这些实测否定本实现的 E2 加速假设；不再扩展同类参数扫描。
22 次退出 bracket/refine 的额外运算是实现中的明确成本，但没有硬件计数，
不能将全部退化归因于某一 GPU 微架构因素。E0/E1 的独立数据也保留。
还测了 512²/1080p、1/4/16 spp 的持久帧循环（含回读）和冷启动离线
pipeline（含 context、编译、编码/磁盘）。完整 median/p10/p90 和原始计时
见 performance.json。跨模型的同任务成本与同模型加速分开。
1080p/16 spp 单笔画持久帧时间，官方 mask 约 26.25 ms，原 Body RK4 .1
约 30.00 ms，C1 E2 约 77.03 ms，Bernstein robust E2 约 86.84 ms；
这些跨模型数据没有显示应用级提速。
共享服务器负载未受本项目控制；occupancy、寄存器、硬件分支发散未测。
部分独立参考裁剪远超建议的 quick/standard 时长，已记录实际耗时和
4/16/32 进程调度；最多 48 个参考进程使用 144 逻辑核中的一部分。
没有把离线参考/编译成本计作 GPU device 提速，也没有减少参考采样来制造结果。

## 6. 长序列、颜色质量与图像

六类路径、三组独立种子，20/100/500/1000 次操作，4096 点。
独立参考按成本使用 4096/1000/100 点，明确超过首轮 32 点；不是全图
每点都求独立参考。1000 次后的 P99 恢复误差（三个种子的中位数，世界单位）：

|family|official_mask|original_unmasked|quintic|best|best_robust|
|---|---|---|---|---|---|
|sparse|2.95863e-05|5.3857e-06|5.87038e-07|7.53946e-07|7.38103e-07|
|cluster|0.276521|0.226006|0.246682|0.230088|0.256106|
|cross|0.626685|0.692665|0.57279|0.602157|0.601054|
|overlap|0.409179|0.422112|0.407394|0.434928|0.432387|
|reversal|0.000104848|4.72195e-06|1.70608e-06|2.14085e-06|2.08819e-06|
|near_axis|0.0421314|0.000502753|0.313682|0.376273|0.38595|

短/稀疏路径的优势不意味着长期任意复合可靠。密集、交叉、重复近轴
可能强烈放大舍入和求解误差；精度消融也不能恢复每笔画后丢失的世界坐标位。
相应独立参考位置差与多尺度序列 Jacobian 见 sequences.json、
precision_sequences.json、sequence_geometry.json。

固定 padded domain [-5,5]² 中三种封闭颜料区域，1000 次 cluster、
1024²×16 spp 的最大相对质量误差：

|method|mass_max_relative_error|
|---|---|
|official_mask|0.0155491|
|original_unmasked|0.000607275|
|quintic|0.000151819|
|best|0.00279397|
|best_robust|0.00179179|

同时保留 256²/4、512²/4、512²/16 的采样收敛结果。若高频细丝仍未
采样收敛，质量误差不能全归因求解器，也不能用低 spp 声称守恒。
原 single/cross/nonpareil/birdwing/random20/random100/zoom 场景保留，
提供 512² 4/16 spp、典型 1080p/16 和高倍裁剪。
Birdwing 只替换有限 rdSegment；rdLine1DS 与周期梳理语义保持原样。
同模型独立参考裁剪使用 16² 像素、64/256/1024 spp，每个样本 DOP853；
高 spp 不等于高空间分辨率，其他全图不是逐样本独立真值。
PSNR、global SSIM 与补充的 11×11 Gaussian windowed SSIM 分开命名。
对原模型的图像差异是行为差异，不能写成新求解器误差。
实际 GPU Bernstein robust 对相同独立参考裁剪的结果如下；颜色恰好相同
使 PSNR 为无穷，坐标仍有非零误差，不能据此声称精确求解。

|spp|n|PSNR|global_SSIM|position_p99|position_max|
|---|---|---|---|---|---|
|64|16384|inf|1|4.14088e-06|5.89144e-06|
|256|65536|inf|1|4.20712e-06|6.33773e-06|
|1024|262144|inf|1|4.1769e-06|7.1237e-06|

补充的 windowed_ssim.json 保存全部可比全图与独立裁剪的窗口 SSIM；
首个子像素的坐标场用于行为差异图，不冒充所有 spp 的误差分布。

## 7. 一次新保留集

选择记录先写入 final_selection.json，随后才执行新 heldout；其 SHA
写入 final_assessment.json。新长度、方向、尺度与种子保持独立。
位置 P99=0.577905、max=5.71399，
invalid=0；状态 REJECT_POSITION。
结构门槛=True，运行/支撑门槛=
False，完整局部门槛=
False；收紧参考最大差异=
3.55866e-09。
失败分组如下：

|region|length|p99|max|
|---|---|---|---|
|near_axis|12|0.00094676|0.00140122|
|near_axis|28|1.96891|4.61838|
|near_axis|63|2.65745|5.71399|
|near_axis|120|3.04012|4.44018|
|stagnation|28|1.90282|2.73918|
|stagnation|63|2.45942|4.58139|
|stagnation|120|2.46384|3.20866|
|scale_rotation|120|1.85753e-05|0.0121834|

最坏输入为 `[-29.432653427124023, 15.574496269226074, 1.0, 0.0, -55.68450164794922, 29.46584701538086, 0.0, 0.0]`，区域 `near_axis`。
锁定后仅做失败诊断：12 个最坏样本的默认/收紧参考最大差异为
8.21046e-09，CPU float64 RK4 .025
与收紧参考的最大差异为 1.14014e-07。
最坏点横向 body64 坐标约 -4.6566e-10，而一次 NumPy float32 坐标变换
将其舍入为零。这与旋转后的近轴消减机制一致；该探针不等同于逐指令 GPU
复刻，不能据此唯一分解所有误差。没有改候选或再次选择留出方案。
独立 h 样本的核心改善=0.000%，
bootstrap 95% 区间=[0.0, 0.0]%。
另外新种子测试 100/1000 次 sparse/cluster/reversal，每类 100 点独立参考。
这里测试的是规则选出的 C1 回退，所以该改善相对 C1 为零；
不把此前 Bernstein 的 10.65% 模型设计改善冒充最终算法通过留出验证。
所有失败保留，没有根据 heldout 重新选择算法或放宽阈值。

## 8. 相关工作、局限与下一步判断

Mixwell 已有尖核、流线不变量、插入/移除共轭和逐样本逆向复合；
Mathematical Marbling/Oseen 已有解析剪切、有限笔画与可逆映射；
CFR-DFK/DDFKs 已有紧支撑 Wendland 无散度核；Darwin/return-flow 文献
早已研究漂移与补偿。零矩、Hamiltonian/RK4/midpoint 都不能单独称创新。
详见 [文献核查](literature.md)，保留主文位置、日期、版本及访问失败。

Kelvinlets 全文链接失效、Lu 2012 出版全文未取得，不能据此排除相关先例。
CFR-DFK 固定查询 SHA dcbf1923f22fabc087a79d9dc0402e384a97689e，未发现许可证，
没有引入其代码。官方 Mixwell SHA/许可及源码保持首轮原样。

有希望继续检验的是“同一有限支撑下补偿分布可控的笔刷设计 + 稳定逐点
求值”的组合；当前改进有限，长期误差和性能代价必须并列。下一轮若继续，
应首先处理长序列条件数/精度与真正的局部结构保持映射，再判断是否有独立
图形学贡献；不能以普通截断或 RK4 宣称顶会新方法。当前交付含负结果，
不承诺实时更快、任意序列守恒或原论文全部图像精确复刻。

## 图与复现

![Kernel design](../outputs/figures/kernel_design.png)
![Conservation](../outputs/figures/conservation.png)
![Performance](../outputs/figures/performance.png)
![Long compositions](../outputs/figures/composition.png)
![Finite-only scene gallery](../outputs/figures/gallery.png)
![Measured error, area and stretch](../outputs/figures/error_area_stretch.png)
![Adaptive boundaries](../outputs/figures/adaptive_boundaries.png)
![Behavior differences](../outputs/figures/behavior_difference_fields.png)

入口见 [round2 README](../README.md)。results.tsv、grouped_results.tsv 和
逐 run NPZ/JSON 记录原始证据，未测项为 NA。大型渲染场与参考缓存保留
在服务器，artifact_inventory.json 记录哈希。独立干净 worktree 的实测
复核结果见 clean_verification.json；若缺失该文件，不能声称该步骤已通过。
