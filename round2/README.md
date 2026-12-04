# Mixwell 第二轮研究

工作分支 `research/round2`，远程工作目录
`ubuntuA6000:/mnt/sda/ubuntu/lkx/papers/paper_dre`。首轮 44 个冻结文件、
原报告与 tag、官方源码保持原样。最终结论见 [中文报告](docs/research_report.md)，
数学边界见 [推导](docs/derivation.md)，失败及框架修正见 experiments/。

以下命令在项目根目录执行，使用项目 `.venv`，需要 NVIDIA EGL/OpenGL 4.3
及已有 C++17 编译器；不安装系统包。新 clone 首先按根 README 校验并解包
`repro/round1-inputs.tar.gz`，恢复原样上游和首轮输入。第二轮独立输入已提交。
下载必须沿用工作站代理：

```bash
export http_proxy=http://127.0.0.1:17891
export https_proxy=http://127.0.0.1:17891
```

连接隧道在工作站保持 `ssh -N ubuntuA6000`；辅助 SSH/SCP 使用
`-o ClearAllForwardings=yes`。本机只作文件传输与审阅。

Smoke（独立数学核查与小规模真实 GPU 求值）：

```bash
.venv/bin/python -m pytest -q round2/tests
.venv/bin/python -m round2.bench.evaluate --family quintic --suite smoke --backend gpu
```

标准同模型实验（22528 个量化输入，独立 float64 DOP853 参考）：

```bash
.venv/bin/python -m round2.bench.evaluate --family quintic --suite standard --split validation --backend gpu
```

复现最终锁定的 C1 诊断回退（没有候选通过全部局部硬门槛；命令成功不等于科学验收通过）：

```bash
.venv/bin/python -m round2.scripts.reproduce_best --suite standard --split validation
```

复核首轮及第二轮冻结输入：

```bash
.venv/bin/python -c 'from scripts.research_integrators import verify_frozen; verify_frozen()'
.venv/bin/python -c 'from round2.bench.evaluate import verify; verify()'
.venv/bin/python -m pytest -q tests candidate_tests round2/tests
```

实验入口：`round2.scripts.search` 是已预注册的 69 配置设计筛选；
`numerical` 是步长/事件/隐式 midpoint 对照；`conservation`、`diagnostics`、
`sequences`、`sequence_geometry`、`profile`、`images`、`mass`、
`reference_images` 生成各自的补充证据。已有同签名 run/reference 缓存会复用；
要测重新计算成本，应在独立干净 worktree 执行。发布快照中的原始 run 不应覆盖。
`freeze`、`upgrade_geometry`、`finalize` 是一次性研究协议工具，不能作为普通
复现步骤反复执行；尤其不能重选参数后复用原 heldout。

共同 API：kernels.spec 提供 `velocity_body/velocity_world`；
solvers.runtime 提供 `reverse_drift`。CPU/GLSL 候选共享源代码，独立参考
不调用这些源代码，采用 beta 积分形式的 cutoff 和 DOP853。
`events=-1/0/1/2` 分别表示朴素积分/capsule/entry/受控 exit 定位。
世界位移与最终位置分开返回；零长笔画恒等；非有限输入拒绝。

公开代码、原始数值指标、分组表、小型结果图和选择记录在 Git。
大幅渲染场、完整参考缓存、论文 PDF、编译库与环境保留在服务器；
artifact_inventory.json 记录它们的大小与 SHA256，脚本可重建这些产物。
论文图像是基于官方场景的重建，不宣称逐幅精确复刻。

独立参考加密见 `reference_convergence`；修正近轴求积的补充证据见
`conservation_refine`。`image_metrics`、`field_plots`、`decision_audit`、
`report` 从已完成的产物生成图表与报告。`experiments/decisions.json`
分开列出连续物理、模型设计、完整数值精度、速度、未完成认证的结论。
Bernstein 的约 10.65% 核心漂移指标改善没有消除恢复/支撑门槛失败；
E2 退出定位在本轮六类吞吐负载上均未加速，长序列也仍有明显误差。
