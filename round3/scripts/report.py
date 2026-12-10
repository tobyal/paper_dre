"""Build reproducible tables, figures and Chinese report from actual evidence."""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from round3 import ROOT
from round3.bench.decisions import candidates,load_run
from round3.configs.methods import method,mode_of
from round3.bench.metrics import distribution

def read(name):return json.loads((ROOT/'experiments'/name).read_text())
def fmt(x):
    if x is None:return 'NA'
    if isinstance(x,str):return x
    if isinstance(x,(int,np.integer)):return str(x)
    if not math.isfinite(float(x)):return str(x)
    return f'{float(x):.6g}'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows])
def tsv(name,rows):
    path=ROOT/'outputs/tables'/name;path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n',restval='NA');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else ('NA' if v is None else v) for k,v in r.items()})

def main():
    assert (ROOT/'experiments/final_complete.json').exists()
    assert (ROOT/'experiments/sequence_references_all_complete.json').exists()
    final=read('final_heldout.json');perf=read('performance.json');seq=read('sequences.json');hseq=read('heldout_sequences.json');images=read('images.json');crops=read('reference_images.json');cert=read('reference_certification.json');audit=read('support_audit.json');choice=final['selection'];sel=final['selected'];g=sel['geometry'];gates=candidates()
    figures=ROOT/'outputs/figures';figures.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.size':10,'figure.dpi':120})
    numerical=[];groups=[]
    for path in sorted((ROOT/'experiments/runs').glob('*/metrics.json')):
        r=json.loads(path.read_text());gg=r.get('geometry',{});numerical.append(dict(run_id=r['run_id'],family=r['kernel']['family'],precision=mode_of(r['kernel']),alpha=r['alpha'],events=r['events'],suite=r['suite'],split=r['split'],position_status=r['status'],p99=r['error_solver']['p99'],maximum=r['error_solver']['max'],outside_max=r['outside_leakage'].get('max'),invalid=r['error_solver']['invalid'],fallback=r['fallback'],step_failure=r['step_failure'],trusted=gg.get('trusted_count'),geometry_n=gg.get('n'),area_p99=gg.get('area',{}).get('p99'),area_all_p99=gg.get('area_all',{}).get('p99'),folds_trusted=gg.get('folds_trusted'),folds_all=gg.get('folds_all'),reverse_p99=gg.get('reverse',{}).get('p99'),steps_p99=r['steps']['p99'],source_sha=r['generated_source_sha256']))
        groups.extend([dict(run_id=r['run_id'],**x) for x in json.loads((path.parent/'grouped.json').read_text())])
    tsv('numerical_runs.tsv',numerical);tsv('grouped_errors.tsv',groups);tsv('local_gates.tsv',[dict(family=r['kernel']['family'],precision=mode_of(r['kernel']),alpha=r['alpha'],events=r['events'],passed=r['gate']['passed'],reasons=r['gate']['reasons']) for r in gates])
    timing=[dict(method=r['method'],n=r['n'],workload=r['workload'],io_dtype=r['io_dtype'],io_bytes=r['io_bytes'],median_ms=r['device_ms']['median'],p10_ms=r['device_ms']['p10'],p90_ms=r['device_ms']['p90'],samples_ms=r['device_ms']['samples']) for r in perf['throughput']];tsv('throughput.tsv',timing)
    frame=[dict(method=r['method'],width=r['width'],height=r['height'],spp=r['spp'],device_ms=r['device_ms']['median'],frame_ms=r['persistent_frame_ms']['median'],readback_ms=r['readback_ms']['median']) for r in perf['frames']];tsv('frames.tsv',frame)
    seqrows=[dict(family=r['family'],seed=r['seed'],count=r['count'],method=r['method'],reverse_p99=r['reverse']['p99'],reverse_max=r['reverse']['max'],reference_n=r['reference']['metadata']['n'] if r['reference'] else None,error_p99=r['reference']['error']['p99'] if r['reference'] else None,error_max=r['reference']['error']['max'] if r['reference'] else None,invalid=r['invalid']) for r in seq+hseq];tsv('sequences.tsv',seqrows)
    identity=[]
    for row in seq+hseq:
        if row['family']!='reversal' or row['kernel'] is None:continue
        fresh=row['seed']==202612107;prefix='heldout-' if fresh else '';key=f"{prefix}reversal-{row['seed']}";st=json.loads((ROOT/'data/application'/f'{key}.json').read_text())[:row['count']]
        for left,right in zip(st[::2],st[1::2]):
            assert np.array_equal(np.array(left['a'],'f4'),np.array(right['b'],'f4')) and np.array_equal(np.array(left['b'],'f4'),np.array(right['a'],'f4')) and np.float32(left['eps'])==np.float32(right['eps'])
        name=f"{key}-{row['count']}"+('' if fresh else '-'+row['method']);z=np.load(ROOT/'outputs/sequences'/f'{name}.npz');candidate=distribution(np.linalg.norm(z['mapped']-z['points'],axis=1));reference_error=distribution(np.linalg.norm(z['reference']-z['points'][z['ref_ids']],axis=1));identity.append(dict(seed=row['seed'],count=row['count'],method=row['method'],candidate=candidate,reference=reference_error))
    (ROOT/'experiments/paired_identity_audit.json').write_text(json.dumps(dict(purpose='Post-selection analytical audit, never used for selection or changed acceptance',basis='Each quantized stroke is paired with its exact endpoint-reversed stroke and equal radius. Unique continuous flow maps compose to identity.',rows=identity),indent=2));tsv('paired_identity.tsv',identity)
    tsv('images.tsv',[dict(scene=r['scene'],method=r['method'],width=r['width'],height=r['height'],spp=r['spp'],device_ms=r['device_ms'],offline_seconds=r['offline_seconds'],finite=r['finite'],status=r.get('status','COMPLETE'),candidate_applied=r.get('candidate_applied'),invalid_field_pixels=r.get('invalid_field_pixels',0),behavior_vs_original_unmasked=r.get('behavior_vs_original_unmasked')) for r in images]);tsv('reference_images.tsv',crops)
    local=[]
    for label,s,a in [('C1 mixed',method(),.1),('C1 state64',method('state64'),.1),('C1 world64',method('world64'),.1),('C1 world64',method('world64'),.05),('Bern mixed',method('mixed','bernstein'),.05),('Bern world64',method('world64','bernstein'),.05)]:
        r=load_run(s,a,3,'validation');local.append((label,r))
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    for ax,key,title in zip(axs,['position','reverse','area'],['Normalized solver P99','Reverse P99 (all 528)','Area P99 (qualified only)']):
        vals=[r['error_solver']['p99'] if key=='position' else r['geometry'][key]['p99'] for _,r in local];ax.bar(np.arange(len(local)),vals,color=['#2d7f9d','#5b989d','#527ca3','#193f68','#c88839','#ae6332']);ax.set_xticks(range(len(local)),[label.replace(' ','\n')+'\nα='+str(r['alpha']) for label,r in local],fontsize=8);ax.set_yscale('log');ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Rotated validation: precision and step size are shown separately');fig.savefig(figures/'precision.png');plt.close(fig)
    n=1048576;works=list(dict.fromkeys(r['workload'] for r in perf['throughput']));lookup={(r['n'],r['workload'],r['method']):r['device_ms']['median'] for r in perf['throughput']}
    speed=[]
    for w in works:
        for label,base,cand in [('mixed', 'mixed_a0.1_e-1','mixed_a0.1_e3'),('world64','selected_naive','selected')]:speed.append(dict(workload=w,n=n,precision=label,speedup=lookup[n,w,base]/lookup[n,w,cand]))
    tsv('speed_challenge.tsv',speed)
    fig,axs=plt.subplots(1,2,figsize=(13,4.5),layout='constrained');x=np.arange(len(works))
    for j,label in enumerate(['official_mask','round2_C1_E2','mixed_a0.1_e3','selected']):axs[0].plot(x,[lookup[n,w,label] for w in works],marker='o',label=label)
    axs[0].set_yscale('log');axs[0].set_ylabel('GPU median ms (1,048,576 points)');axs[0].legend(fontsize=8)
    for label in ['mixed','world64']:axs[1].plot(x,[r['speedup'] for r in speed if r['precision']==label],marker='o',label=label)
    axs[1].axhline(1.5,color='gray',ls='--',label='1.5x challenge');axs[1].axhline(1,color='gray',lw=.5);axs[1].set_ylabel('Same-model / precision / alpha speedup');axs[1].legend(fontsize=8)
    for ax in axs:ax.set_xticks(x,works,rotation=25,ha='right');ax.grid(alpha=.2)
    fig.savefig(figures/'performance.png');plt.close(fig)
    families=['sparse','cluster','cross','reversal','near_axis'];fig,axs=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for label in ['official_mask','round2_C1','mixed','selected']:
        vals=[];errs=[]
        for fam in families:
            rr=[r for r in seq if r['family']==fam and r['count']==1000 and r['method']==label];vals.append(np.median([r['reverse']['p99'] for r in rr]));errs.append(np.median([r['reference']['error']['p99'] for r in rr if r['reference']]) if label!='official_mask' else np.nan)
        axs[0].plot(families,np.maximum(vals,1e-18),marker='o',label=label)
        if label!='official_mask':axs[1].plot(families,np.maximum(errs,1e-18),marker='o',label=label)
    axs[1].axvspan(.5,1.5,color='gray',alpha=.14,label='cluster reference unconverged')
    for ax in axs:ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=20)
    axs[0].set_title('1000 strokes: finite reverse P99, 3-seed median');axs[1].set_title('Reference difference P99 (diagnostic)');axs[0].set_ylabel('World-space distance; one mixed failure retained');axs[1].set_ylabel('World-space distance (100 reference points)');fig.savefig(figures/'sequences.png');plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,7.5),layout='constrained')
    for row,label in enumerate(['official_mask','selected']):
        for col,scene in enumerate(['single','cross','random100']):
            im=Image.open(ROOT/'outputs/images'/f'{scene}-{label}-512x512-16spp/image.png');axs[row,col].imshow(im);axs[row,col].axis('off');axs[row,col].set_title(f'{scene} / {label}')
    fig.suptitle('Same scenes and colors; model behavior comparison, not solver error');fig.savefig(figures/'gallery.png');plt.close(fig)
    validation_rows=[[label,r['alpha'],r['error_solver']['p99'],r['error_solver']['max'],r['geometry']['reverse']['p99'],r['geometry']['area']['p99'],f"{r['geometry']['trusted_count']}/528"] for label,r in local]
    speedrows=[[w,lookup[n,w,'mixed_a0.1_e3'],lookup[n,w,'selected'],lookup[n,w,'selected_naive']/lookup[n,w,'selected']] for w in works]
    framerows=[[r['method'],f"{r['width']}x{r['height']}",r['spp'],r['device_ms'],r['frame_ms']] for r in frame if r['spp']==16 and r['method'] in ['official_mask','original_unmasked','mixed','selected']]
    seqtable=[]
    for fam in families:
        for label in ['official_mask','round2_C1','mixed','selected']:
            rr=[r for r in seq if r['family']==fam and r['method']==label and r['count']==1000];seqtable.append([fam,label,float(np.median([r['reverse']['p99'] for r in rr])),float(np.median([r['reference']['error']['p99'] for r in rr])) if rr[0]['reference'] else None,sum(r['invalid'] for r in rr)])
    hrows=[[r['family'],r['count'],r['reference']['error']['p99'],r['reference']['error']['max'],r['reverse']['p99'],r['invalid']] for r in hseq]
    identityrows=[[r['seed'],r['candidate']['p99'],r['candidate']['max'],r['reference']['max']] for r in identity if r['method']=='selected' and r['count']==1000]
    maxref=max(r['difference']['max'] for r in cert['rows']);passed=sum(r['gate']['passed'] for r in gates)
    conv=read('sequence_reference_convergence.json');unique_conv={r['family']:r for r in conv};convrows=[[fam,r['default']['n'],r['difference']['p99'],r['difference']['max']] for fam,r in unique_conv.items()]
    repair=read('published_failure_repair.json');repairrows=[[r['mode'],r['alpha'],r['error']['p99'],r['error']['max']] for r in repair['rows']]
    clean=read('clean_reproduction.json');tests=(ROOT/'experiments/clean_repro_1.log').read_text().strip().splitlines()[-1]
    status='通过冻结局部硬门槛' if final['passed'] else '未通过冻结局部硬门槛：'+', '.join(final['reasons'])
    decisions=[dict(scope='Fresh heldout local numerical gates',passed=final['passed'],reasons=final['reasons']),dict(scope='Speed challenge against same precision/model/alpha',threshold=1.5,rows=speed),dict(scope='Continuous Bernstein physical-design gain',status='Inherited Round 2 evidence, no new optimization'),dict(scope='Global exact area/reversibility',status='NOT CERTIFIED; excluded ill-conditioned geometry and long-sequence errors disclosed')]
    (ROOT/'experiments/decisions.json').write_text(json.dumps(decisions,indent=2))
    sections=[f'''# 第三轮研究报告：旋转近轴精度、支撑判定与尾段成本

本轮完成了上一轮数值失败的有界延续。新留出集结果为 **{status}**。
锁定方案为 C1 quintic、Rc=10、R0=5、全双精度世界状态、RK4 alpha=0.05、E3 后方外部尾段跳过。
它解决了已观测的旋转近轴位置误差与支撑泄漏问题，但计算代价高；不能据此声称获得实时高精度守恒求解器。
连续模型无散度、局部数值通过、长序列质量与性能是四项独立结论。

## 1. 继承、预注册与证据范围

基线提交 `6e39ef5c52275d9469ffd20f544d00ffdb894e7b`；新分支 `research/round3-20261210`。
新增附件 SHA256 为 `f663fecc6b65dcf5d7ec37e953dfc8e3fcbcc51b7a828b752c3800b4a3727e44`，与旧任务书一致。
既有 1632 个跟踪文件保留，第一轮 44 文件冻结与第二轮 manifest 均核查。
官方源码 SHA `33d1a1c305628511510e1b7340652b8919c93e34`、MIT 许可均沿用，源码未修改。
所有实验在远程项目 `.venv` 中执行；本轮复用已有依赖和参考缓存，无新增软件下载。
代理仍为经工作站转发的远程 `127.0.0.1:17891`。

只预注册 8 组主假设；先 C1 三种精度 × 三种事件 × 三种步长 quick 筛选，再完整开发/验证与固定 Bernstein 转移。
新开发/验证各 22528 点，所有区域旋转；新留出 24640 点、独立种子与长度。
冻结单组位置 P99≤2e-4、max≤.002、异常/回退/步数失败为 0、外部位移严格为 0。
几何采用同精度朴素 RK4 alpha=.1 的相对门槛，面积加性容限由输出精度决定，未按结果放宽。
完整门槛通过数为 {passed}/{len(gates)}。
失败配置和所有 grouped 原始误差均保留，详见 `outputs/tables/`。

## 2. 方法与数学边界

旧旋转近轴输入在 float32 坐标旋转中把很小的横向坐标舍入到轴线；重跑旧代码复现归一化误差最大 5.7139908414。
本轮使用 `precise double` 坐标积与累加，将已量化输入误差和后续算术误差分开。
mixed 保留补偿单精度积分与输出；state64 提升内部积分；world64 同时保留逐笔画世界坐标双精度。
运算顺序和融合对消减误差的影响见 [NVIDIA Floating Point 官方说明](https://docs.nvidia.com/cuda/floating-point/index.html)。
该机制不是新的连续笔刷模型；单纯提高内部精度无法恢复已丢失的世界输出信息。

支撑判定采用 capsule 距离与 `32*epsilon64*(1+|rx|+|ry|+L/eps)` 向内舍入带。
开发/验证共 45056 点的 exact Fraction 谓词审计与 float64 分类一致，外部 {sum(r['exact_exterior'] for r in audit['rows'])} 点在三种模式均输出精确 0。
采样中没有落入边界内舍入带的点；这不能证明所有实数输入的严格无截断。
保守带的数学含义和域外限制必须保留，不能称为实数精确支撑算法。

E3 在普通近似 RK4 步已到后方外部后跳过剩余零速度长度，不进行 E2 的 22 次退出细化。
它不提供精确退出时刻，也不声称 RK4 离散精确保面积。测试验证其与 E1 的离散结果一致而减少尾部步骤。

对公开的旧最差 12 点重新在 GPU 求值，使用加严独立参考；这里只是回归证据，不是新留出：

'''+table(['模式','alpha','P99','max'],repairrows)+'''

## 3. 开发与验证

下面均为新验证集；恢复误差为全体 528 点，面积只在独立参考认可的有限差分样本上汇总。

'''+table(['方案','alpha','位置 P99','位置 max','恢复 P99','面积 P99','可信 J'],validation_rows)+'''

![不同精度的局部误差](../outputs/figures/precision.png)

state64 的 alpha=.05 在开发恢复相对门槛失败；完整原因见 local_gates.tsv。
同 alpha=.1 的三种算术位置误差接近，world64 的显著收益在恢复误差；锁定方案进一步减半步长，因此不能把其位置误差的全部改善归因于精度模式。
部分 mixed 方案恢复误差很大而仍满足相对同精度基线门槛，这是门槛含义的限制，不能隐去。
固定 Bernstein 在修复后的算术下重测，但不再次搜索权重。
上一轮约 10.65% 核心漂移指标收益、约 1.51% 补偿能量变化属于继承的连续模型证据。
本轮按冻结的验证位置 P99 选择简单 C1，不将物理设计收益混成求解器精度收益。

''',f'''## 4. 独立参考与新留出

开发/验证两种物理模型各抽样 175 点，默认与加严 DOP853 最大归一化差 {fmt(maxref)}，低于 1e-6。
选择记录在首次新留出求值前提交：`{final['lock_commit']}`。
留出求值后没有重选方案、改变阈值或重写基准。

'''+table(['指标','新留出结果'],[
['位置 P99',sel['error_solver']['p99']],['位置 max',sel['error_solver']['max']],['失败分组',len(sel['violations'])],['外部 max',sel['outside_leakage']['max']],['可信面积 P99',g['area']['p99']],['全体面积 P99（含不可信 FD）',g['area_all']['p99']],['恢复 P99（全体）',g['reverse']['p99']],['恢复 max（全体）',g['reverse']['max']],['可信 J / 总数',f"{g['trusted_count']}/{g['n']}"],['可信 / 全体负 determinant',f"{g['folds_trusted']}/{g['folds_all']}"],['留出参考加严差 max',final['reference_convergence']['difference']['max']]])+'''

全体负 determinant 与大面积误差包含独立参考也无法认证的病态有限差分样本；不能把它们当作已证明的折叠，也不能据可信子集宣称全域无折叠。
最差位置与分组见 final_heldout.json、各 run 的 raw.npz / grouped.json。

## 5. 长序列与世界状态

应用驱动首版在 dense cross 的 4096 点、1000 笔画单次调用后返回全零，连外部点也被改变；新上下文独立复现约 4.5 秒后全零且 GL_NO_ERROR。
底层驱动原因未最终查明。首版全部 150 组序列及代码保存在 archive/application_v1，不能当作科学结果。
版本 2 将序列分成 32 笔画批次，增加外部恒等哨兵；渲染按单个 supersample 和像素块调度，并检查输出场。
短序列及小图颜色/场与旧实现逐位相同，另有完整 1000 笔画有效输出回归测试，新增 3 项均通过。
应用驱动新 manifest 在重评前冻结，所有序列和完整帧/图像重新执行。单笔画候选、独立参考、输入与阈值没有改变，吞吐 shader library 源码完全相同，已有吞吐结果保留。

第二次重跑明确捕获 mixed 密集恢复轨迹中的非有限点，哨兵正常。版本 3 保留其 NaN 终止状态，只继续求值其余独立样本，显式计数正向/恢复失败；不修补候选或隐藏失败。
版本 2 的中止记录也完整归档，版本 3 全部序列重新执行，Renderer 与吞吐代码保持版本 2 原样。所有分位数对有限值计算，必须结合 invalid 列解读，含失败的行不算完整通过。

3 个新种子 × 5 类序列 × 100/1000 笔画 × 4096 点。
每组 C1 连续模型独立参考至少 100 点，所有三种子均补齐；对照原 mask 的误差主要用恢复度量，不能用 C1 参考充当它的真值。
下表为 1000 笔画、三种子 P99 的中位数，单位是世界坐标距离，不是单笔画归一化误差。

'''+table(['序列','方法','恢复 P99 中位数','同模型参考 P99 中位数','失败点合计'],seqtable)+'''

![长序列误差](../outputs/figures/sequences.png)

1000 笔画参考默认/加严差值如下；相同 C1 物理模型的重复算术标签只计一次。
这是有限子集检查，不是所有初值或任意精度参考认证。

'''+table(['序列','点数','参考差 P99','参考差 max'],convrows)+'''

病态复合可能放大有限 double 坐标变换误差；若参考差不可忽略，相应参考误差只能作为诊断而非可靠认证。
本次 cluster1000 的默认/加严参考最大差约 0.223，明确未完成可靠收敛认证。因此密集长序列的“候选对参考误差”只能作诊断，不能作为已认证绝对误差；同样不能将新种子的此类参考误差当作可靠真值结论。
near_axis1000 子集差约 6.7e-9，结果较稳定，但仍只是 12 点检验。直接 GPU 正反向误差不依赖这两套参考。
新独立序列种子 202612107 只在锁定后执行：

'''+table(['序列','笔画','参考 P99','参考 max','恢复 P99','失败点'],hrows)+'''

长序列误差和病态近轴敏感性不能由单笔画位置门槛排除。本轮没有新的全序列独立面积认证，不能声称完整守恒挑战已解决。

另作未参与选型的解析核对：reversal 场景经逐对验证，端点互换、半径相同；连续流与其反向流相消，因此完整序列的精确映射为恒等。下表直接比较 4096 点与初始位置，同时列出 100 点 DOP853 参考偏离该恒等真值的最大值。

'''+table(['种子','候选对恒等 P99','候选对恒等 max','数值参考对恒等 max'],identityrows)+'''

## 6. GPU 性能

同一 EGL context，预编译程序，按 dtype 持久缓冲，5 次预热、15 次随机交替计时并读取消费输出。
世界双精度 I/O 字节数为单精度的 2 倍，所有配置的原始 15 个计时都提交。
以下为 1,048,576 点；加速比相对相同模型、精度、alpha 的朴素 RK4，避免以弱原型当唯一对照。

'''+table(['负载','mixed .1 E3 ms','world64 .05 E3 ms','world64 同步长加速'],speedrows)+'''

![吞吐量与公平加速比](../outputs/figures/performance.png)

1.5× 目标逐负载判定保存在 decisions.json，不能把相对旧 E2 的改进说成相对强基线的普遍加速。
共享 A6000 的硬件状态保存在 performance.json；没有锁频、独占或硬件 occupancy/寄存器计数。

持久帧管线包含同步与读回，GPU timer 与完整帧耗时分列：

下表采用版本 2 的有界 dispatch，5 次预热、15 次交替，顺序种子 202612110。
GPU query 覆盖全部分块调用；原未分块计时也作为历史记录保留，不与修复后帧管线混用。

'''+table(['方案','分辨率','spp','GPU ms','帧 ms'],framerows)+'''

冷启动 context、编译、编码/保存成本另外保存在 cold_pipeline 和图像指标，不与热态吞吐混用。
全双精度方案的精度改善没有带来实时性能，混合精度更便宜但恢复/长序列质量仍有限。

## 7. 图像与采样

固定 single/cross/random20/random100/zoom 场景，512²、4/16 spp，代表 single/zoom 另输出 1080p16。
有限笔画保持双精度状态至最终着色；zoom 是含无限与内部有限笔画的复合控制，版本 4 显式采用完整官方库，所有标签均为同一个继承控制，不是五个候选比较。
同颜色、同采样下与原模型的 PSNR/global SSIM 是行为比较，不能归为数值求解误差。

![官方与第三轮场景对比](../outputs/figures/gallery.png)

版本 3 图像尝试中，较长帧的总 GPU query 返回 4294967295 或零，6 个计时无效，已归档且不用作性能结论。
版本 4 为每个有界 dispatch 独立查询并求和，全部图像重新执行；完整同步/读回/离线时间另列。计时标记不合法时设备时间为 NA，绝不把零当作极快。
复合 zoom 的 mixed 替换曾误改内部有限笔画并产生非有限点；独立复现后修正为整个继承控制库，并新增逐位相等回归测试。
这些修正不改变有限候选物理模型、参数或冻结局部门槛；版本链与原产物均保留。

60 个图像尝试中 55 个通过有限值检查。1080p16 的完整官方复合控制在新上下文中独立复现 2 个非有限坐标像素（颜色仍有限）；五个标签共用该控制，均明确标为 FAILED_NONFINITE_CONTROL。
原始坐标数组与诊断 PNG 保留，官方源码未修改，不能将图像外观正常当作有效坐标映射。剩余失败记录由 complete_images 处理，协议与源码哈希在 failed_control_recording.json，未改变任何候选或门槛。

独立参考裁剪为 16×16，64/256/1024 spp，每个采样点都有标量 DOP853。
复用冻结第二轮同物理模型、同字节输入的参考缓存，校验 key、SHA、坐标变换及 flow 源代码等价；候选位移重新在 GPU 求值。
裁剪用统一 CPU 解析网格着色，完整场景则是实际 GPU 着色，两种证据不混称。

'''+table(['候选','spp','位置 P99','PSNR','global SSIM'],[[r['method'],r['spp'],r['position_error']['p99'],r['comparison']['psnr'],r['comparison']['global_ssim']] for r in crops])+'''

## 8. 交付与研究判断

代码、输入、成功/失败原始输出、分组 TSV、图像和检查命令位于 round3/；
大型缓存/渲染场仅留服务器，artifact_inventory.json 提供 SHA256，独立工作树记录见 clean_reproduction.json。
复现入口和依赖见 README。所有早期冻结文件逐项核对，旧轮结论原样保留。

'''+f'干净工作树源提交 `{clean["source_commit"]}`；实际测试结果：`{tests}`。另重新执行 352 点 smoke 与 22528 点标准 GPU 候选，全部完成；使用同一项目虚拟环境，未声称独立硬件/二进制环境。'+'''

第三轮提供了有证据的数值修复与明确的性能负结果。更便宜的精度保持方案、病态长序列以及完整离散守恒仍是后续问题；本轮停止候选搜索，不扩大支撑、不利用新留出调参。
完整未完成认证清单见 [limitations.md](limitations.md)。
''']
    (ROOT/'docs/research_report.md').write_text('\n'.join(sections));print('Report and tables generated',len(numerical),len(groups),len(seqrows),flush=True)

if __name__=='__main__':main()
