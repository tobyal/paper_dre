# Mixwell round 1

## GitHub publication

Published from the research server to [tobyal/paper_dre](https://github.com/tobyal/paper_dre).

- [Research report (Chinese)](docs/research_report.md)
- [Replication report](docs/replication_report.md)
- [Experiment ledger](experiments/results.tsv) and [grouped results](experiments/grouped_results.tsv)
- [Result figures](docs/figures.md)
- [Source audit](docs/source_audit.md), [derivation](docs/derivation.md), [literature](docs/literature.md)

The original scientific snapshot remains tagged `round1-results-v1`.
The publication snapshot is tagged `github-round1-v1`; it adds the figures,
reproduction archive, and repository navigation without changing the frozen benchmark.

Clone and restore the exact frozen inputs on a compatible Linux GPU machine:

```bash
git clone https://github.com/tobyal/paper_dre.git
cd paper_dre
git switch --detach github-round1-v1
(cd repro && sha256sum -c SHA256SUMS)
tar -xzf repro/round1-inputs.tar.gz
python3 -m venv .venv
source .venv/bin/activate
PIP_CONSTRAINT="$PWD/build-constraints.txt" python -m pip install -r requirements.lock
python -c 'from scripts.research_integrators import verify_frozen; verify_frozen()'
python -m pytest -q tests candidate_tests
python -m scripts.run_candidate --method bodyrk4_0.2 --suite standard --backend gpu
```

For downloads on ubuntuA6000, use the workstation proxy described below.
The archive contains the pinned official GLSL with its original notices;
[LICENSE](LICENSE) preserves the upstream MIT license. Large rendered fields,
paper PDFs, virtual environments, and compiled libraries remain on the server;
[artifact_inventory.json](experiments/artifact_inventory.json) records the original binary evidence.
The `deliverables/` bundle workflow below refers to the server's separate archives.


权威目录：`ubuntuA6000:/mnt/sda/ubuntu/lkx/papers/paper_dre`。
Windows 的 `E:/codex_projects/paper_dre` 只是传输和审阅副本。
先读 `docs/research_report.md`；复现范围见 `docs/replication_report.md`。

保留稳定笔刷坐标 RK4 的 `bodyrk4_0.2`（标准域速度选项）和
`bodyrk4_0.1`（精度选项）；所有时间查表方案因固定正确性门槛失败而拒绝。
GPU 核心加速不能外推到完整渲染，逐 Figure 匹配与全域结构认证未完成。

## 当前服务器上复核

```bash
cd /mnt/sda/ubuntu/lkx/papers/paper_dre
source .venv/bin/activate
export http_proxy=http://127.0.0.1:17891
export https_proxy=http://127.0.0.1:17891
python -m mixwell.env
python -c 'from scripts.research_integrators import verify_frozen; verify_frozen()'
python -m pytest -q tests candidate_tests
python -m mixwell.bench run --method baseline --suite smoke --backend cpu
python -m scripts.run_candidate --method bodyrk4_0.2 --suite quick --backend cpu
python -m scripts.run_candidate --method bodyrk4_0.2 --suite standard --backend gpu
python -m scripts.run_candidate --method bodyrk4_0.1 --suite standard --backend gpu
python -m mixwell.render --method bodyrk4_0.2 --scene birdwing --res 512 --spp 4
```

`scripts.run_candidate` 是任务书 candidate CLI 的等价入口，使用冻结评价器，
创建唯一 run ID。CPU 使用同后端 B0 及相同 rho/floor；GPU 使用冻结门槛。
普通 baseline CLI 支持 `report --run-id 实际ID`。

远程代理端口经 SSH 反向隧道访问工作站同端口代理。隧道连接须保持；辅助
SSH/SCP 使用 `-o ClearAllForwardings=yes` 避免重复绑定。若需重建隧道，
现有 alias 已配置 RemoteForward，在工作站运行 `ssh -N ubuntuA6000`。

## 在新目录从归档复现

交付目录 `deliverables/` 包含 Git 历史 `round1-source.bundle` 与
`round1-inputs.tar.gz`；后者保存原样冻结输入/参考/场景、LUT、官方 GLSL
和几何输入。校验值在 `deliverables/SHA256SUMS`。需要已有 Python 3.10、
C++17 编译器和 NVIDIA EGL/OpenGL 4.3 驱动；本项目不安装系统包。

在新目录执行，不覆盖现有研究目录：

```bash
git clone /path/to/round1-source.bundle round1-reproduction
cd round1-reproduction
git switch --detach round1-results-v1
tar -xzf /path/to/round1-inputs.tar.gz
python3 -m venv .venv
source .venv/bin/activate
# 在本服务器下载时，先按上文 export 代理。
PIP_CONSTRAINT="$PWD/build-constraints.txt" python -m pip install -r requirements.lock
python -m mixwell.env
python -c 'from scripts.research_integrators import verify_frozen; verify_frozen()'
python -m pytest -q tests candidate_tests
python -m scripts.run_candidate --method bodyrk4_0.2 --suite standard --backend gpu
```

首次 C++ 编译发生在预热前，GLSL 编译及 buffer 传输不计入 device query。
直测用 5 次预热、15 次重复；完整 pipeline 性能另测。`requirements.lock`
固定直接依赖；当前 venv 继承 system-site-packages，完整环境记录在
`experiments/environment.json`，不是跨平台二进制环境锁。

若不使用输入归档，可在新的实验目录按固定种子重建：

```bash
python -m mixwell.bench generate --config configs/benchmark.yaml
python -m mixwell.bench reference --config configs/benchmark.yaml --split development --workers 8
python -m mixwell.bench reference --config configs/benchmark.yaml --split validation --workers 8
python -m mixwell.bench reference --config configs/benchmark.yaml --split heldout --workers 8
```

新求解的缓存/NPZ archive hash 可能不同，不能直接替换原冻结清单并称为同次
实验。复核报告首选交付归档。官方完整源码可经代理另行 clone
`https://github.com/dougjam/mixwell-2026.git`，checkout
`33d1a1c305628511510e1b7340652b8919c93e34`。

## 研究与诊断入口

以下模块从项目根目录以 `python -m scripts.NAME` 执行。部分重写汇总
JSON/图片，应在新的审阅副本重跑；原始逐 run 结果保留。

| Module | 功能 |
|---|---|
| `research_integrators` | 全部 24 个 CPU 积分器/投影配置；先检查相同 midpoint 控制 |
| `build_time_lut --size 64 128 256` | 通用函数采样、离线成本、单调表 |
| `evaluate_gpu_and_lut` | GPU 晋级与线性 LUT quick，失败不晋级 |
| `cubic_time_experiment` | 三次表及固定门槛评估 |
| `hybrid_experiment` | 固定物理域混合回退 |
| `gpu_workloads` | 5 种工作负载、3 种规模，同 EGL context 交替计时 |
| `render_and_compare` | 候选场景、图像差异、独立 B2 裁剪 |
| `stress_and_composition` | 极端 guard 与 20/100 笔画，可复用 stress cache |
| `scene_performance` | Birdwing/random100，1/4/16 spp 完整 pipeline |
| `time_coordinate_diagnostics` | j 比值关系和远场相消 |
| `final_diagnostics` | fallback 成本、64/256 spp 对照 |
| `refine_sampling` | 增加 1024 spp；在 final_diagnostics 后执行 |
| `heldout_geometry` | 独立 held-out 几何，沿用 v2 有效性规则和固定 floor |
| `final_artifacts` | 从已有数据生成 TSV、报告、图，不改算法/门槛 |

`final_validation` 是首次选择/held-out 的一次性脚本，已有
`experiments/final_selection.json` 就拒绝重跑，防止事后重新选择。
结果在 `experiments/final_validation.json`；重测固定方案用
`scripts.recheck_finalists`，它创建新的结果目录，不改原选择和结果。

P5 权威版本为 `replication-v2`，44 项哈希在 `configs/frozen_manifest.json`。
`freeze_baseline` 与 `correct_geometry_validity` 是历史过程，不在冻结区重跑。

## 文件与限制

* `experiments/results.tsv`：各配置/suite 历史，旧参考/框架记录标记 superseded。
* `experiments/grouped_results.tsv`：长度/G0–G5/mask 分组；JSON 保留完整数据。
* `experiments/failures.md`、`framework_corrections.md`：失败与修复记录。
* `outputs/baseline`、`outputs/best`：浮点坐标、线性 RGB、展示图、差异图。
* `outputs/reference`：独立参考裁剪与误差图；复合误差为世界单位。
* `outputs/figures`：Pareto、分组、性能、守恒、图像对照。
* `experiments/artifact_inventory.json`：未入 Git 的二进制产物大小与 SHA256。

图像为官方库重建，不是官方截图。共享 GPU 时钟/其他任务未控制。
硬件 profiler 计数、全域误差界、B3 补丁关闭的完整实验和可选方法未完成。
项目没有修改系统依赖、父仓库或其他用户进程。首轮科学快照封存后，已按用户授权从服务器发布至上述 GitHub 仓库。