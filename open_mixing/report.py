"""Generate a report and publication-ready figures from saved measurements."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from open_mixing import ROOT


def load(name):
    return json.loads((ROOT/'experiments'/f'{name}.json').read_text())


def table(headers,rows):
    def display(x):
        return f'{x:.5g}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(display(x) for x in r)+' |' for r in rows])


def grouped(rows, keys):
    result={}
    for r in rows:
        k=tuple(r[key] for key in keys)
        result.setdefault(k,{})[r['mode']]=r
    return result


def main():
    dev,held,physics=load('development'),load('heldout'),load('physics')
    baseline,periodic,progress=load('baseline'),load('periodic'),load('progressive')
    crop,history=load('independent_crop'),load('long_history')
    fused,fused_lock=load('fused_confirm'),load('fused_lock')
    schedule=load('dipole_schedule')
    frozen_log=(ROOT/'experiments/clean_reproduction.log').read_text()
    assert 'CLEAN_WORKTREE_REPRODUCTION_PASS' in frozen_log
    source_commit=frozen_log.splitlines()[0]
    out=ROOT/'outputs/figures'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key,v in grouped(fused,['family','width','height','spp']).items():
        full=v['official_full']['median_ms']
        selected=v[fused_lock['selected']]['median_ms']
        rows.append([*key,full,v['staged_grid64']['median_ms'],v['fused_scan']['median_ms'],selected,full/selected,
                     v[fused_lock['selected']]['index_bytes']/1024,v[fused_lock['selected']]['index_build_seconds']*1000])
    ratios=[r[8] for r in rows]
    assert len(rows)==6 and all(x['exact'] and x['finite'] for x in fused)
    with (out/'fused_confirm.tsv').open('w',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['family','width','height','spp','official_full_ms','staged_grid64_ms','fused_scan_ms','fused_grid64_ms','speedup','index_KiB','build_ms'])
        writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(10.2,4.2),layout='constrained')
    ticks=np.arange(len(rows))
    for i,(label,idx) in enumerate([('Official full scan',4),('Staged + index',5),('Fused scan',6),('Fused + index',7)]):
        ax.bar(ticks+(i-1.5)*.19,[r[idx] for r in rows],width=.18,label=label)
    ax.set_yscale('log')
    ax.set_xticks(ticks,[f'{family}\n{w}×{h}, {spp} spp' for family,w,h,spp,*_ in rows],fontsize=9)
    ax.set_ylabel('Frame median (ms, including readback)')
    ax.set_title('Independent paths, identical pixels across all four pipelines')
    ax.grid(axis='y',alpha=.25)
    ax.legend(ncol=2,fontsize=9)
    fig.savefig(out/'confirmed_performance.png',dpi=160)
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(10.4,5.9),layout='constrained')
    for j,name in enumerate(['curve','dense','comb']):
        for i,model in enumerate(['official','dipole']):
            path=ROOT/'outputs'/f'{name}-overview-384x256-4spp-{model}-grid64'/'image.png'
            axs[i,j].imshow(Image.open(path))
            axs[i,j].set_title(f'{name} / {model}')
            axs[i,j].axis('off')
    fig.suptitle('Common paths and sampling, two different physical models')
    fig.savefig(out/'model_comparison.png',dpi=155)
    plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(12,2.8),layout='constrained')
    for ax,n in zip(axs,[1,4,16,64]):
        ax.imshow(Image.open(ROOT/'outputs/curve-official-progressive'/f'{n}spp.png'))
        ax.set_title(f'{n} spp')
        ax.axis('off')
    fig.suptitle('Progressive reuse on a cropped curve scene')
    fig.savefig(out/'progressive.png',dpi=145)
    plt.close(fig)
    pos_rows=[[r['method'],r.get('normalized',r.get('absolute_magnitude'))['p99'],r.get('normalized',r.get('absolute_magnitude'))['max']] for r in baseline['rows']]
    velocity_rows=[[r['model'],r['length_r'],r['position_over_r']['p99'],r['inverse']['p99'],r['area']['p99'],r['folds'],r['core_drag_ratio']] for r in physics]
    history_rows=[[r['scene'].removeprefix('heldout_'),r['count'],r['model'],r['inverse']['p99'],r['inverse']['max'],r['inverse']['invalid']] for r in history]
    grid_rows=[]
    for r in held:
        if r['model']!='official' or r['mode']!='grid64':continue
        b=next(x for x in held if x['mode']=='official_full' and all(x[k]==r[k] for k in ['scene','view','width','height','spp']))
        grid_rows.append([r['scene'].removeprefix('heldout_'),r['view'],r['width'],r['spp'],b['median_ms'],r['median_ms'],b['median_ms']/r['median_ms'],r['visits_mean'],r['strokes'],r['equivalent']])
    vis_rows=[]
    for r in dev:
        if r['model']!='dipole' or r['mode']!='grid64':continue
        b=next(x for x in dev if x['scene']==r['scene'] and x['model']=='official' and x['mode']=='grid64')
        vis_rows.append([r['scene'],r['interface_density']/b['interface_density'],b['median_ms'],r['median_ms']])
    base_speed=float(np.exp(np.mean(np.log(ratios))))
    content=f'''# 二维流体混合开放式实验报告

在 RTX A6000 上，保留官方有限笔画的数值实现，将反向求值与源纹理采样合并，再用按时间顺序组织的空间索引跳过局部支撑域外操作。六个独立验证配置全部逐像素一致，完整帧中位耗时提高 **{min(ratios):.2f}–{max(ratios):.2f} 倍**，几何平均 {base_speed:.2f} 倍。1080p 4 spp 随机稀疏历史从 **{rows[1][4]:.1f} ms 降到 {rows[1][7]:.1f} ms**。试验性的涡旋模型在短笔画上有较小面积误差，但未满足密集长历史的恢复要求，且长笔画输运偏强。

## 基线与测量范围

从第三轮公开提交 `543382d` 建立独立分支。前置核对包括 P5 首轮 44 项冻结哈希、第二及第三轮清单、逐文件继承哈希、原官方源码及原有 51 项测试。原论文和补充材料的推导、官方源代码和图案实现覆盖记录见 [来源复核](source_notes.md)。本轮重放官方中点、遮罩、Newton、无限拟合和代表图案，并重新运行第三轮全双精度 C1 的单笔画与有限渲染对照。Nonpareil 与 BirdWing 使用离线 GLSL 场景重建。论文在其他 GPU 与图形接口上的性能只用于定位问题。 [原论文项目](https://dougjam.github.io/mixwell-2026/)

352 点旋转诊断中，有限方法的表值为相对各自目标的归一化位移误差。无限拟合另用 32 个正离轴高度，表值为单位半径下横向漂移幅值的绝对差，标量积分截至有限远场。官方有限实现的尾误差受极近轴样本影响，图案中的误差不能由这批困难点比例外推。

{table(['对照','P99','最大值'],pos_rows)}

实验在 Ubuntu 项目虚拟环境和真实 EGL 上运行。正式计时每配置 2 次预热、5 次交替，端到端包含调度、同步、缓冲读回和 RGB 结果构造。冷启动、索引构建与 PNG 编码写盘另有实测字段。显存报告的是可核算的设备缓冲与源纹理字节数，整个驱动进程的峰值占用未测。在共享 GPU 上测量，保留逐次时间，单毫秒量级排名可能随负载变化。

## 首轮系统探索

空间网格以每 32 笔画的位集保存候选，以量化后端点的保守包围盒构建。每点从较新的笔画向较旧的笔画执行，应用一笔后以当前位置重新查询尚未访问的位。网格只缓存操作范围，不缓存最终位置或图像。精确的边界分类仍由官方笔刷完成。块包围盒、32² 位集和 64² 位集在五个开发场景中都与扫描保持一致。64² 位集按开发集耗时锁定于 `b6eae6d`，下表使用新场景与种子。

{table(['场景','视域','宽','spp','全扫描 ms','索引 ms','倍数','每点调用','笔画数','完全一致'],grid_rows)}

稀疏场景的调用数量大幅下降，但单用索引时收益受缓冲读写、调度和读回限制。密集裁剪中查找重入频繁，整体反而变慢。这个结果促使后续直接合并整个单样本管线。

## 合并求值后的独立确认

单个样本在 GPU 内完成坐标初始化、整段历史反向复合、一次源纹理采样并累加。粒子坐标在同一着色器内传递，省去独立调度与中间坐标缓冲访问。对照为使用同一官方 GLSL 的全扫描和正常批处理。另测合并后的完整扫描，以分辨合并与索引各自的贡献。三个新开发种子只用于选择方案，固定 `fused_grid64` 后提交 `e96233c`，三个确认种子才开始使用。下表展示全部确认配置与同时测量的对照。

{table(['路径','宽','高','spp','官方全扫描 ms','分离+索引 ms','合并全扫描 ms','合并+索引 ms','倍数','索引 KiB','构建 ms'],rows)}

![相同图像下的帧耗时](outputs/figures/confirmed_performance.png)

六个确认场景的 RGB 最大差均为 0。合并对密集和曲线有收益，密集情况下索引仍可能反向增加成本。1080p 稀疏场景从合并全扫描的 {rows[1][6]:.1f} ms 进一步降至 {rows[1][7]:.1f} ms。稀疏低分辨率单样本预览约 {rows[0][7]:.1f} ms，1080p 4 spp 在该配置约 {1000/rows[1][7]:.1f} 帧每秒，尚未达到 60 Hz。所有帧速率均根据返回图像的实测耗时计算。冷启动不计入热态帧对比，逐场景重新建索引并在记录中报告成本。索引适用于有限局部笔画，视野外起点、任意裁剪和逐笔坐标变化都纳入验证。保守浮点包围盒在本研究输入范围验证过，任意极端尺度分类尚无形式证明。

## 渐进显示、周期性与视觉

固定场景、历史和相机时，Sobol 样本按前缀继续累加。曲线裁剪的每个阶段与同样本预算重新渲染逐值一致。256 spp 为高采样同模型图像，PSNR 展示抽样变化。独立参考另覆盖一个 24×16、64 spp 单笔画裁剪，每个点使用独立标量积分或解析子流，统一解析着色；该裁剪不覆盖整幅复杂场景。自定义 PNG、257×193 输出、非对称裁剪和逐步更新命令均实跑。

{table(['累计 spp','新增阶段 ms','对 256 spp PSNR dB','等于重算'],[[r['spp'],r['end_ms'],r['sampling_difference_to_256']['psnr'] if r['sampling_difference_to_256']['psnr'] is not None else '相同',r['identical_to_restart']] for r in progress])}

![固定裁剪上的累积采样](outputs/figures/progressive.png)

{table(['同模型裁剪','位置 P99','位置最大','参考加严差最大','像素最大差'],[[r['model'],r['position']['p99'],r['position']['max'],r['reference_convergence']['max'],r['result']['maximum']] for r in crop])}

对同向、可整除的 Nonpareil 与 Gel-Git，以官方库实现全像素、逐行和周期条带三种方式，像素一致。逐行利用 x 不影响位移，周期又将高度压到 256 行。图像着色和主机读回仍占主要成本，保存更小的漂移场对端到端收益较小。这是受控周期构造，原论文 BirdWing 的逐阶段周期计划仍需在同硬件完整复现。

{table(['宽','高','spp','方式','缓冲字节','帧 ms','差值 max'],[[x['width'],x['height'],x['spp'],x['mode'],x['drift_buffer_bytes'],x['median_ms'],x['image']['maximum']] for x in periodic])}

## 不同物理模型与长历史

不同模型试验以一对紧支撑涡旋脉冲输运流体。每个半径 `3ε` 的子流保持距离，旋转角随中心距离按三次多项式衰减，沿笔画移动以对称次序复合。连续子流的极坐标面积元保持不变。独立参考在双精度下用极坐标施加映射。大数取整会改变实际步序，复现实验中 `L/ε=8` 的 GPU 调度为 {schedule[2]['gpu_steps']} 步、独立参考为 {schedule[2]['independent_steps']} 步，两者的位移差包含子步定义发生变化的影响。该差值与原模型相比的行为变化分别保存。

{table(['模型','L/ε','同模型位置 P99/ε','恢复 P99','可信面积误差 P99','可信负 det','核心输运/原理想流'],velocity_rows)}

双涡旋长笔画核心输运达到原理想流的约 7 倍，图案高频和边缘较多不代表等效物理。下表的界面代理值取相邻像素的平均颜色差，以同场景官方值归一化。它可识别过弱输运，但不能排除因过强输运产生的伪高频。`L/ε=26` 的面积 P99 约 0.00304，超过冻结的 0.003 门槛。紧支撑 C1 全双精度在多数诊断中误差较小，成本高于混合精度。

{table(['场景','界面代理相对值','官方 ms','涡旋 ms'],vis_rows)}

![同路径的物理模型差异](outputs/figures/model_comparison.png)

长历史对正向再反向后的恢复误差直接比较初始坐标，无需假定密集长历史存在已收敛的 ODE 真值。全部 4096 点分位数及异常计数如下，单模型对照与同场景渲染保留。密集历史中全双精度改善恢复误差，仍存在较大尾部。涡旋的密集恢复远超 2e-4 门槛，因此保留为失败模型。

{table(['场景','笔画数','模型','恢复 P99','恢复 max','非有限点'],history_rows)}

## 已交付与仍待验证

独立工作树 `{source_commit}` 使用同一服务器、GPU 与项目虚拟环境，53 项测试通过，另有 1 项继承 SciPy 警告。实际 GPU smoke 和命令行预览复跑通过。首版 smoke 因小图输出缓冲不足停机，修复采样数量后才进行正式比较。工作树首试少了空输出目录，已按 README 补建后复跑。首版跨格测试取了过大的位移阈值，修订为直接判定网格单元变化，原记录保留。冻结文件与源码均有校验记录。

原任务的高分辨率质量证据仍限于独立单笔画裁剪及同模型采样收敛。尚未完成病态密集历史的任意精度参考和整场面积认证，互动编辑更换视角或历史时需要重新累加。未复刻每个论文图案，也未测浏览器界面输入延迟或官方 HLSL 的原生提交管线。已经确认的性能收益对应本研究的同 GPU GLSL 实现。

下一轮最有依据的系统方向是按历史局部重叠程度选择扫描或索引，并把显示留在 GPU 端以减少读回。物理方面优先研究与长笔画输运强度匹配的模型，并在创建操作时统一离散脉冲序列，解除浮点边界处的调度歧义。任何新的调度准则需用新的留出种子确认。
'''
    (ROOT/'research_report.md').write_text(content)


if __name__=='__main__':
    main()
