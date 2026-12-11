# 原论文、补充材料与官方代码复核

原论文由圆柱势流构造 Sharp Mixwell 的速度核。§3 将 Maxwell 横截面漂移和有限时间流线求解分开。§4 的插入映射、圆柱对流和移除映射给出共轭关系，以及笔刷坐标下的流函数。有限笔画的逆向求值和位移局部化见 §5.4。§5.5–5.8 描述分段路径、曲线切向、梳齿叠加与漂移补偿。§6 逐个样本抖动、反向查询源纹理并累积，周期加速根据后缀操作周期的最小公倍数确定可重用区域。§7 对比 Newton 实现并展示复杂图案。阅读了服务器缓存的正文与补充材料，并渲染检查正文第 9–13 页和补充第 1–4 页。缓存 SHA 见 `experiments/baseline.json`。 [正文](https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-paper.pdf) · [项目页](https://dougjam.github.io/mixwell-2026/)

补充 §1.1–1.4 对有限笔画以不完全椭圆积分计算飞行时间，采用单调预调节 Newton 反解，再施加插入和移除。它描述同一连续流动，浮点实现另加近轴位移补丁。§2 展示轴线病态、端点尖点和时间截断。本轮在相同样本上分别运行官方中点、官方位移遮罩和原始 Newton 路径，与标量 DOP853 对照。无限拟合用原始 `rdLine1DS`，参考有限尾部独立积分。 [补充材料](https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-supplemental.pdf)

官方代码固定在 `33d1a1c305628511510e1b7340652b8919c93e34`、MIT。重点核查 `Mixwell.glsl` 中 `rdSegmentM`、`rdSegment`、`rdLine1DS`、`rdNonpareil`、`rdGelGit`、`rdTriWaveComb`，以及精简 `MixwellBrush.glsl` 的中点实现。已有 P5 基线和 Round 3 矩阵、位移、图案与渐进采样产物继续可复现。本轮使用原库离线重建，采用 GLSL/EGL，而论文含 HLSL、Houdini、WebGPU 等不同应用和设备，时长仅用于解释瓶颈来源。代表图案实跑 single、Nonpareil、BirdWing、random20，另独立重建严格周期对照。 [官方代码](https://github.com/dougjam/mixwell-2026)

本轮涡旋模型借鉴 Hamilton 流的对称复合。每个固定中心子流在极坐标上保持半径，角坐标增加只依赖半径的函数，因此保留面积测度 `r dr dφ`，可用负相位求逆。配对正负涡旋近中心产生沿笔画方向的速度。对称复合保持每个子流的面积和反转性质，GPU 有限精度结果需独立检查。这个物理模型有外加涡旋运动，既无刚性圆柱也无求压步骤。 [Hairer、Lubich、Wanner，几何数值积分讲义](https://www.hairer.org/papers/gni.pdf)
