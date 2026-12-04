# 首轮继承核查

第二轮从干净 HEAD `954716086ee3cae74ec337db8951f688b3f3a9f1`
建立 `research/round2`。开始时不存在同名分支；保留原 tag。
用户本轮明确要求完成后从服务器推送 GitHub，覆盖任务书中“未授权不推送”
的默认限制。只推送第二轮分支，不覆盖首轮分支/tag。

44 项首轮冻结哈希通过，原 `tests candidate_tests` 为 22 passed。
原 axis_long 测试保留一条 SciPy RuntimeWarning，未隐藏。
同一原 standard 输入上的实测：

|方法|P99 归一化位置误差|GPU median ms|
|---|---:|---:|
|官方 B0|0.0699503976600|0.098624|
|Body RK4 .2|0.000206179208|0.081536|
|Body RK4 .1|0.0000149921702|0.156160|

完整证据见 inherited_audit.json、inherited_tests.log、inherited_gpu_standard.json。
两档 RK4 与 B0 误差复现吻合；性能只描述本次共享 RTX A6000 负载。
开始时四块 GPU 均有其他用户任务，不修改时钟，不结束其他进程。
继承时原代理隧道已失效，工作站重建 SSH reverse forwarding 后所有新文件
下载经 127.0.0.1:17891。没有系统安装，只有项目虚拟环境与项目构建目录。

首轮上游 SHA、许可证、原始 reference、接受标准、评价器、数据、图案语义
保持原样。第二轮把“同核数值误差”与“改变连续模型后的行为误差”分开。
