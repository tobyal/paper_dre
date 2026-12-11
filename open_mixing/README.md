# Mixwell 开放式系统实验

运行目录为服务器 `/mnt/sda/ubuntu/lkx/papers/paper_dre`。本实验沿用项目 `.venv`、NVIDIA EGL/OpenGL 4.3 和已固定的依赖。历史验证、实验结果和开放问题见 [中文实测报告](research_report.md)。

新 clone 可按根目录 README 校验并解包 `repro/round1-inputs.tar.gz`。创建输出目录后运行 GPU smoke。

```bash
mkdir -p open_mixing/data open_mixing/outputs open_mixing/experiments
.venv/bin/python -m open_mixing.experiment smoke
.venv/bin/python -m pytest -q open_mixing/test_system.py
```

使用自己的图像和有序笔刷历史。每段用 `a`、`b` 两个二维端点与正半径 `eps` 表示，曲线与重复笔刷通过有序分段列表输入。叠加顺序采用反向逐段查询。源 PNG 转换为线性 RGB，然后在 `[-1,1]²` 上平铺。渐进预览各阶段共享累加状态，输出 PNG 使用 sRGB。每个渲染任务绑定一套图像、历史、分辨率和区域，修改其中任意输入时创建新任务。

```bash
.venv/bin/python -m open_mixing.render \
  --strokes open_mixing/data/cli_path.json \
  --texture open_mixing/data/cli_texture.png \
  --size 257 193 --region -.53 .61 -.28 .46 \
  --spp 1 4 16 --method fused_grid64 \
  --output open_mixing/review/my_render
```

`--scene sparse` 等场景可直接调用。`--method fused_scan` 适用于比较密集历史的扫描成本。`official`、`mixed`、`world64`、`dipole` 分别运行官方、两种已验证的紧支撑算术和实验涡旋路径。 `dipole` 属于探索模型，报告明确列出其失败门槛。

独立参考与重新生成图表使用 `open_mixing.quality`、`open_mixing.periodic`、`open_mixing.long_history` 和 `open_mixing.report`。`experiment development` 和 `fused_experiment pilot` 会写入并提交选择锁，适合在新研究分支运行。已发布选择的只读核验见两份锁文件的哈希。`experiment heldout`、`fused_experiment confirm` 使用已提交的锁与独立种子。重新测量请在独立工作树进行，以保留发布数据。

代码与小型原始数组、计时、图像、失败日志提交 Git。占用较大的渲染场和参考缓存按 `experiments/artifacts.json` 记录于服务器。实验比较测量渲染结果返回到主机的时间，自定义命令另报 PNG 编码与写盘时间。
