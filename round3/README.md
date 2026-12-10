# 第三轮：旋转近轴精度与紧支撑尾段成本

远程目录 `/mnt/sda/ubuntu/lkx/papers/paper_dre`，分支
`research/round3-20261210`。新附件与第二轮任务书相同；本轮针对上一轮的
旋转近轴失败继续实验。第一、二轮全部 1632 个既有跟踪文件保持原样。
结论、失败和适用范围见 [中文研究报告](docs/research_report.md)。

以下命令均在服务器项目根目录执行。使用已有项目 `.venv`，要求 NVIDIA
EGL/OpenGL 4.3 和 C++17 编译器。新 clone 先按根 README 校验并安全解包
`repro/round1-inputs.tar.gz`；固定依赖在根 `requirements.lock`，实际环境
记录在 `experiments/environment.json`。本机仅作传输与审阅。

下载沿用工作站代理转发到远程 `http://127.0.0.1:17891`，辅助 SSH/SCP
使用 `-o ClearAllForwardings=yes`，不安装系统软件。

Smoke（352 点，实际重新执行 GPU）：

```bash
.venv/bin/python -m round3.scripts.reproduce_best --suite smoke --split validation
```

标准实验与锁定候选复现（22528 点，独立同模型参考）：

```bash
.venv/bin/python -m round3.scripts.reproduce_best --suite standard --split validation
```

第一、二轮原命令不变；测试与冻结文件核查：

```bash
.venv/bin/python -m pytest -q tests candidate_tests round2/tests round3/tests
.venv/bin/python -c 'from scripts.research_integrators import verify_frozen; verify_frozen()'
.venv/bin/python -c 'from round2.bench.evaluate import verify; verify()'
.venv/bin/python -c 'from round3.bench.evaluate import verify; verify()'
```

`configs/frozen_manifest.json` 冻结参考、评价器、输入、阈值和预注册范围；
`application_manifest.json` 冻结 3 种子长序列输入及生成器。
`experiments/final_selection.json` 在新留出集首次求值前单独提交。
不要反复执行 `freeze`、`application_inputs` 或 `final_evaluate` 来重选参数。
已有正式 run 保留原始值；普通复现入口不覆盖它们。

研究流水线依次为 `search`、`profile`、`profile_application_v2`、`sequences`、`images`、
`final_evaluate`。`certify_reference`、`support_audit`、
`sequence_references_all` 提供独立补充证据，`report` 从已完成产物生成
表格与科学图。完整实验成本较高，尤其 A6000 全双精度渲染。

`mixed` 为双精度坐标与支撑判定、补偿单精度积分及输出；`state64`
增加双精度内部积分但保留单精度 I/O；`world64` 保留双精度世界坐标。
E3 只跳过普通 RK4 步已到达后方外部后的零速度尾段，**不是精确退出定位**。
保守支撑判定会截掉边界内极薄舍入带，不能称为实数精确分类。
所有方法使用相同已量化输入，模型差异与求解误差单列。

代码、原始数值输出、分组 TSV、参考子集、图像与报告提交 Git。
大型参考缓存、全分辨率场数组和编译产物留在服务器，由
`experiments/artifact_inventory.json` 记录 SHA256；脚本可重建。
公开图像是官方场景重建。独立参考图像仅覆盖明确标注的小裁剪区，
其参考缓存来自冻结第二轮，第三轮候选位移重新在 GPU 执行。

应用驱动 v1 的密集长调用曾产生未报错的全零输出；异常产物和代码完整保留在
`archive/application_v1/`。v2 采用有界调度和输出哨兵，新增 manifest 与 3 项回归测试，
受影响的序列、帧和图像全部重评。`profile_application_v2` 是本次版本化修复工具，
复用已冻结且 shader 未改变的吞吐数据，仅重测帧管线；不要据此声称重新测了全部吞吐。

v3 另将长序列非有限轨迹作为独立点的显式失败保留，继续其他点，正向和恢复失败
均计数。含失败的分位数只覆盖有限值，不能当作完整通过。v2/v3 manifest 与归档
保留版本链，数值候选与阈值未修改。

v4 将长图像计时改成逐 dispatch 查询求和，并把复合 zoom 的整个官方库作为共同
控制。早先饱和/零计时与混合笔刷误改控制的产物已归档，全部图像重测。
密集 1000 笔画的独立参考未可靠收敛；报告中明确将相关绝对误差标为诊断。

1080p16 官方复合控制另有 2 个非有限坐标像素。`complete_images` 按独立冻结的
失败记录协议保存剩余控制尝试，再完成参考裁剪；这些图像明确标为失败，不修改上游。
