# 有界文献核查

日期：2026-12-04（Asia/Shanghai）。本地下载通过工作站转发代理
127.0.0.1:17891；下载 URL、失败和 SHA 见 experiments/downloads.json。
没有将全文或第三方源码重新许可或提交为本项目原创。以下不构成穷尽查新。

|文献及原文位置|读取内容、可迁移项及边界|
|---|---|
|[Mixwell, TOG 2026](https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-paper.pdf), §4.1、§5.4.2、§7.5、§8；补充 §1.1|已读本地全文。mask 是位移局部化；不变量和插入/移除共轭已存在。有限段数值积分、逐点逆向复合是继承项。不能称新发现。精确图像复现仍继承 PARTIAL 状态。|
|[Ni et al., CFR-DFK, 2025 arXiv v1](https://arxiv.org/html/2504.01913v1), §4 Eq.12–14、§4.2、Appendix A/B、limitations|已读全文并目检 p7 公式/流线图。矩阵 DFK 与 Wendland C4 提供紧支撑、解析空间导数；任务是流场重建而非独立有限笔画映射。与本轮 C3 重合，不能声称 C3 新颖。|
|[Xing et al., DDFKs, 2026 arXiv v1](https://arxiv.org/html/2601.17693v1), §4 Eq.7–14、§5|已读全文并目检 p3。动态核采用初始化、物理优化、重初始化，利用紧支撑空间哈希。迁移核形式及导数，不移植模拟器或优化全局流场。预印本身份保留。|
|[Lu et al., Mathematical Marbling, 2012](https://doi.org/10.1109/MCG.2011.51)|出版信息已核实；完整出版 PDF 未取得。另读[共同作者公式说明](https://people.csail.mit.edu/jaffer/Marbling/Mathematics)：指数衰减线剪切、复合和显式逆已存在；该页面不等同出版全文。|
|[Jaffer, Oseen Flow in Paint Marbling, 2018 v4](https://arxiv.org/abs/1702.02106), §3–7、§Reversibility|已读 13 页全文及 p5 图/涡量公式。有限短笔画、速度场积分和可逆复合均有先例；指数远尾不是严格紧支撑。不能把新的有限笔画概念当原创。|
|[Regularized Kelvinlets, 2017](https://doi.org/10.1145/3072959.3073595)；[Sharp Kelvinlets, 2019 作者页面](https://graphics.stanford.edu/~djames/publications/)|作者页面核实多尺度快速衰减、尖核及 Laplacian 局部化；Pixar PDF 两条链接均重定向 HTML，全文核查未完成。快速衰减不等于有限支撑；不据摘要排除全部相关构造。|
|[Eames–Belcher–Hunt, 1994, Drift, partial drift and Darwin’s proposition](https://discovery.ucl.ac.uk/id/eprint/1330436/1/download.pdf)；[Eames–Gobby–Dalziel, 2003](https://discovery.ucl.ac.uk/id/eprint/131401/1/download10.pdf), Introduction、§2.3、§3|检索服务可读原稿页；本地完整下载 HTTP403。已核查无限路径/平面漂移、回流及极限条件讨论。这里的紧支撑零矩是经典保测/散度恒等式，与回流思想重合；不是直接套用三维刚体 Darwin 附加质量公式。|
|[Eames–McIntyre 1999](https://doi.org/10.1017/S0305004198003223)|仅出版摘要核查；不据此声称证明细节已读。|
|[Anchor Flow Maps 2026](https://doi.org/10.1111/cgf.70474)；[Generalized Kernel Interpolation 2026](https://arxiv.org/abs/2601.18364)|第一轮已有调研/下载，本轮只保留结构保持表示背景；没有采用其算法，未重新开启通用 LUT 搜索，也不以摘要判定本轮新颖性。|

检索词：compactly supported divergence-free vector fields；volume preserving
localized deformation brush；area preserving marbling finite stroke；Darwin drift
return flow zero net drift；compact support potential flow brush；geometric
integration cusp Hamiltonian flow；volume preserving generating function splitting；
Mathematical Marbling Lu 2012 pdf；Regularized Kelvinlets 2017 pdf。
结果筛选以原论文/作者页面为准；搜索引擎日期不当作论文日期。

上游 Mixwell SHA=33d1a1c305628511510e1b7340652b8919c93e34，
许可及原始文件沿用首轮 docs/source_audit.md，保持不变。
CFR-DFK 仓库许可/版本信息单独保存 upstream_metadata.json；本轮没有拷贝其实现。
未明确获得许可的第三方代码均不引入。创新性判断必须等待行为、补偿、
效率和可复核实验组合，而不是“流函数截断+RK4”的命名。
