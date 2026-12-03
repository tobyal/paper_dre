"""Assemble evidence, never synthesize measurements or change acceptance rules."""
import csv,hashlib,json,pathlib,subprocess
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mixwell import ROOT
from mixwell.bench.data import load
from scripts.research_integrators import verify_frozen

def read(p):return json.loads((ROOT/p).read_text())
def fmt(x):
    if x is None or x=='NA':return 'NA'
    if isinstance(x,str):return x
    return f'{x:.6g}'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(h.replace('|','\\|')for h in headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(fmt(v).replace('|','\\|')for v in row)+' |'for row in rows])+'\n'
def write_tsv(p,cols,rows):
    with (ROOT/p).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=cols,delimiter='\t',extrasaction='ignore');w.writeheader()
        for row in rows:w.writerow({k:('NA'if row.get(k) is None else str(row.get(k,'NA')).replace('\t',' ').replace('\n',' '))for k in cols})

def main():
    verify_frozen();fig=ROOT/'outputs/figures';fig.mkdir(exist_ok=True)
    manifest=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest()
    upstream='33d1a1c305628511510e1b7340652b8919c93e34'
    limits=read('configs/acceptance_standard.json');valid=np.array(limits['geometry_limits']['reliable'],bool)
    gc=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases']
    def geom(m,mask=None):
        if not m.get('geometry'):return {}
        sel=valid.copy()
        if mask is not None:sel&=gc[:,3]==mask
        det=np.array(m['geometry']['area']['0.003']['det'])[sel];rev=np.array(m['geometry']['reverse_values'])[sel]
        return dict(area_p95=float(np.percentile(abs(det-1),95)),area_p99=float(np.percentile(abs(det-1),99)),reverse_p99=float(np.percentile(rev,99)),folds=int((det<=0).sum()),n=int(sel.sum()))
    cols='run_id timestamp stage experiment_id git_sha upstream_sha benchmark_sha hypothesis method parameters backend dtype suite workload n_samples n_reference_unresolved time_ms_median time_ms_p90 baseline_time_ms speedup epos_mean epos_p95 epos_p99 epos_max area_p95 area_p99 reverse_p99 invariant_p99 invalid_count fallback_count precompute_s lut_bytes image_psnr status evidence_path notes'.split()
    rows=[];runs=[];groups=[]
    for p in sorted((ROOT/'experiments/runs').glob('*/metrics.json')):
        d=json.loads(p.read_text());runs.append(d);arg=d.get('args',{});rid=d.get('run_id',p.parent.name)
        suites=[s for s in ['quick','standard']if s in d]or ['direct']
        for suite in suites:
            m=d if suite=='direct'else d[suite];dec=d.get('standard_decision'if suite=='standard'else'decision',{})
            status=d.get('status','NA');notes=[]
            if 'baseline-'in rid and rid<'20261203T1719':status='SUPERSEDED_REFERENCE';notes.append('Invalid earlier reference; retained for audit')
            elif d.get('benchmark_sha')and d['benchmark_sha']!=manifest:status='SUPERSEDED_FRAMEWORK_V1';notes.append('See framework_corrections.md')
            ti=m.get('timing',{});pos=m.get('position',{});speed=dec.get('speedup');tm=ti.get('median');info=d.get('table',{})
            pre=info.get('precompute_seconds')
            if info.get('extra_precompute_seconds')is not None:pre=read('data/lut/time_256.json')['precompute_seconds']+info['extra_precompute_seconds']
            notes+=['Geometry columns use the v2 reference-certified subset; pooled masks; full values retained','Recorded git_sha is starting HEAD; source snapshot/final tag capture uncommitted additions']
            if not d.get('timestamp'):notes.append('timestamp derived from UTC run_id')
            stamp=d.get('timestamp')
            if stamp is None:
                try:stamp=datetime.strptime(rid.split('-')[0],'%Y%m%dT%H%M%S%f').replace(tzinfo=timezone.utc).isoformat()
                except ValueError:stamp='NA'
            row=dict(run_id=rid+(':'+suite if suite!='direct'else''),timestamp=stamp,stage='Replication'if 'baseline-'in rid else'Research',experiment_id=d.get('experiment_id','P2'),git_sha=d.get('git_sha'),upstream_sha=d.get('upstream_sha',upstream),benchmark_sha=d.get('benchmark_sha'),hypothesis=d.get('hypothesis',d.get('experiment_id','Baseline reproduction')),method=d.get('method',arg.get('method')),parameters=json.dumps(d.get('parameters',{'method':d.get('method',arg.get('method'))})),backend=d.get('backend',arg.get('backend')),dtype=d.get('dtype',arg.get('dtype')),suite=m.get('suite',arg.get('suite',suite)),workload=m.get('split',arg.get('split','development')),n_samples=pos.get('count'),n_reference_unresolved=m.get('reference_unresolved'),time_ms_median=tm,time_ms_p90=float(np.percentile(m['timing_ms'],90))if m.get('timing_ms')else None,baseline_time_ms=tm*speed if tm is not None and speed is not None else None,speedup=speed,epos_mean=pos.get('mean'),epos_p95=pos.get('p95'),epos_p99=pos.get('p99'),epos_max=pos.get('max'),invalid_count=m.get('invalid'),fallback_count=d.get('fallback_count'),precompute_s=pre,lut_bytes=info.get('bytes_online'),status=status,evidence_path=str(p.relative_to(ROOT)),notes='; '.join(notes))
            row.update(geom(m));rows.append(row)
            for key,v in m.get('groups',{}).items():groups.append(dict(run_id=row['run_id'],status=status,backend=row['backend'],method=row['method'],suite=row['suite'],group=key,**{'epos_'+k:v['position'].get(k)for k in ['mean','p95','p99','max']},invariant_p99=v.get('invariant',{}).get('p99')))
        # An index to actual shared logs, clearly distinguished from a captured per-run log.
        index={'scope':'Post-run provenance index; not a contemporaneous stdout capture','command':d.get('command'),'parameters':d.get('parameters',{'method':d.get('method',arg.get('method'))}),'exit_code':d.get('exit_code'),'metrics_file':'metrics.json','shared_logs':{'R1':'experiments/integrator_search_v2.log','R1-GPU':'experiments/gpu_lut_evaluation.log','R3-01':'experiments/gpu_lut_evaluation.log','R3-02-R4-02':'experiments/cubic_experiment.log','R3-03':'experiments/hybrid_experiment.log'},'source_snapshot':'experiments/source_snapshot.json'}
        (p.parent/'provenance_index.json').write_text(json.dumps(index,indent=2))
    final=read('experiments/final_validation.json')
    for r in final:
        m=r['metrics'];p=m['position'];g=geom(m)
        rows.append(dict(run_id='final-'+r['split']+'-'+r['method'],stage='R5',experiment_id='R5-final',upstream_sha=upstream,benchmark_sha=manifest,method=r['method'],parameters=json.dumps({'method':r['method']}),backend='gpu',dtype='f32',suite='standard',workload=r['split'],n_samples=p['count'],n_reference_unresolved=m['reference_unresolved'],time_ms_median=m['timing']['median'],time_ms_p90=float(np.percentile(m['timing_ms'],90)),baseline_time_ms=r['baseline']['timing']['median'],speedup=r['decision']['speedup'],epos_mean=p['mean'],epos_p95=p['p95'],epos_p99=p['p99'],epos_max=p['max'],invalid_count=m['invalid'],status=r['decision']['status'],evidence_path='experiments/final_validation.json',notes='Selection fixed before heldout; geometry repeated development subset; no tuning afterward; final selection timestamp in final_selection.json',**g))
        for key,v in m['groups'].items():groups.append(dict(run_id=rows[-1]['run_id'],status=r['decision']['status'],backend='gpu',method=r['method'],suite=r['split'],group=key,**{'epos_'+k:v['position'][k]for k in ['mean','p95','p99','max']},invariant_p99=v['invariant']['p99']))
    write_tsv('experiments/results.tsv',cols,rows)
    write_tsv('experiments/grouped_results.tsv',['run_id','status','backend','method','suite','group','epos_mean','epos_p95','epos_p99','epos_max','invariant_p99'],groups)
    baseline=read('outputs/baseline/baseline_standard.json');cpu=read('outputs/baseline/cpu_search_baselines.json')
    gpu=read('experiments/gpu_search.json');integ=read('experiments/integrator_search.json')
    lookup={r['run_id']:r for r in runs};lut=read('experiments/lut_search.json')+[read('experiments/cubic_search.json'),read('experiments/hybrid_search.json')]
    workloads=read('experiments/gpu_workloads.json');scenes=read('experiments/scene_performance.json');crops=read('experiments/reference_crops.json');stress=read('experiments/stress_composition.json');fallback=read('experiments/fallback_costs.json')
    report=[]
    report.append('''# Mixwell 第一轮实验报告

日期：2026-12-04（Asia/Shanghai）。权威工作目录：`/mnt/sda/ubuntu/lkx/papers/paper_dre`，远程 `ubuntuA6000`。下载通过本机代理的 SSH 反向转发完成。

## 结论与适用范围

已完成数值基线复现、版本化冻结和 9 组／29 个唯一参数配置的有界研究。保留 `bodyrk4_0.2` 作为标准测试域的速度候选，`bodyrk4_0.1` 作为较慢的高精度选项。收益来自稳定笔刷坐标实现加普通 RK4；本轮没有证据支持“新流线不变量”“新解析流动坐标”或普适 1.5–2× 加速。线性、三次和混合时间查表全部因固定正确性门槛失败而拒绝。

两个最终方案通过开发集、独立 validation 和 held-out 的冻结位置/结构门槛，且没有无效输出。这里的通过仅限已测标准域与参考可信的结构子集。极端 guard 区域仍不等于理想连续模型，100 笔画复合仍可能有显著误差；不能授予全域结构保持认证。完整离线渲染收益仅约 1.00–1.05×，挑战目标未达成。GPU 核心的 KEEP_SPEED_PROVISIONAL 不等于端到端应用的全面验收。

## 复现、来源和评估边界

官方源码固定为 `33d1a1c305628511510e1b7340652b8919c93e34`，保留 MIT。官方 GLSL 在 NVIDIA RTX A6000 的 EGL/OpenGL 4.3 上原样编译，CPU 为同表达式 C++17 f32/f64 移植；CPU 禁止 fast-math，`-ffp-contract=off`。GLSL 的驱动 FMA/逆平方根细节未强行控制。服务器共 4 张 A6000，本轮单 GPU；共享主机时钟及其他任务不受控制。

P0–P3 数值路径和 P4 S0–S5 官方库重建已完成。Shadertoy 交互页面/完整参数未能取得，官方逐 Figure 匹配为 PARTIAL，不能将输出当作论文原图。已生成 512²/4 spp、两个 1920×1080/16 spp 场景和两种 128² 裁剪的 64/256 spp 对照。来源细节见 `source_audit.md`，阅读范围见 `literature.md`。

任务书对 B3 的“不同物理模型”描述与原文不一致：论文 §7.5/式 (24) 与补充 §1.1 明确给出插入—圆柱对流—移除与 Sharp Mixwell 的共轭关系。B3 的奇异性补丁和有限精度 Newton 仍需单独衡量，本轮从未把它作为 B2 真值。[原论文](https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-paper.pdf)，[补充材料](https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-supplemental.pdf)。

独立 B2 为稳定解析速度表达式的二维 DOP853（rtol=1e-10、atol=1e-22、max_step=.5）；更紧子集为 1e-12/1e-24/.1。标准集 24,576 条包含 12,288 次独立无遮罩求解；其中 2,162 次做容差交叉验证，最大差 2.3584e-10，无 unresolved。10,126 次未逐点双算，不能称每点获得误差证明。validation：24,576 条，2,148 次检查，最大差 1.5031e-10；held-out：27,648 条，2,382 次检查，最大差 1.6705e-10，均无已识别 unresolved。遮罩版由同一无遮罩位移乘官方 mask，非截断速度场。

开发长度 .1/1/2/5/10/20/50/100，held-out 长度 .3/3/7/15/35/75；种子分别 20261203/20261204/20261205。所有位置误差为位移误差除以 ε，G0–G5 与两种 mask 全部保留。所有指标逐组检查，不以全局 P99 代替难点门槛；相对余量 rho=.02 与数值 floor 保持冻结。

P5 先冻结 `replication-v1`，后用独立证据修复两处评价器问题：CPU 误用了 GPU 几何门槛；强拉伸处有限差分假收敛。完整记录见 `experiments/framework_corrections.md`。生成 `replication-v2` 后全部 24 个积分器配置重跑；v1 结果保留并在总账标为 SUPERSEDED。v2 几何集合：768 点中 690 点满足独立 B2 无遮罩 det≈1 且多尺度一致，78 点的几何判定不可靠，原始值保留；位置测试不排除这些点。没有因候选成绩或 held-out 调整门槛。

## 同后端的数值对照

以下 GPU 开发集表分别列 mask；时间是两个 mask 合并批次的 device elapsed median（不重复相加）。位置列是合并批次 P99，area/reverse 为该 mask 的冻结可信几何子集；后者的差分尺度为 .003。标为 quick 的失败项仅 3,072 条，不能与 standard 24,576 条的时间直接排名。最终方法本身就是稳定坐标的普通 RK4，不能另算一个“结构方法”来放大收益。
''')
    header=['Method','Model / dtype / backend','Suite','Mask','Median ms','Speedup','P99 position (pooled)','P99 area','P99 reverse','Invalid','Precompute / LUT bytes','Status']
    rr=[]
    for name,m,dec in [('Official B0',baseline,{'speedup':1,'status':'BASELINE'})]+[(r['method'],r.get('standard',r['quick']),r.get('standard_decision',r['decision']))for r in gpu]:
        for mask in [0,1]:
            g=geom(m,mask);rr.append([name,'regularized / f32 / GPU',m['suite'],mask,m['timing']['median'],dec['speedup'],m['position']['p99'],g['area_p99'],g['reverse_p99'],m['invalid'],'0 / 0',dec['status']])
    report.append(table(header,rr))
    report.append('CPU quick 同批次比较（3,072 条、mask 合并）。调小世界坐标 midpoint 的步长并不能消除 float32 近轴粘滞；调整更大步长会违反分组约束。表中的较高 LUT 速度不代表可接受算法。')
    rr=[]
    selected=['midpoint_0.025','midpoint_0.05','midpoint_0.1','midpoint_0.2','rk4_0.2','rk4_0.4','bodymid_0.05','bodyrk4_0.1','bodyrk4_0.2']
    for r in [lookup[r['run_id']]for r in integ if r['method']in selected]+lut:
        m=r['quick'];dec=r['decision'];g=geom(m);inf=r.get('table',{});rr.append([r['method'],m['timing']['median'],dec['speedup'],m['position']['p99'],m['position']['max'],g['area_p99'],g['reverse_p99'],m['invalid'],inf.get('bytes_online','NA'),len(dec['violations']),r['status']])
    report.append(table(['Method (f32 CPU)','Median ms','Speedup','P99 position','Max position','P99 area pooled','P99 reverse pooled','Invalid','LUT bytes','Violated constraints','Status'],rr))
    report.append('完整每配置、每 suite 总账见 `experiments/results.tsv`；分长度/G0–G5/mask 的位置与不变量统计见 `experiments/grouped_results.tsv`。总账 invariant_p99 在没有可正确汇总的原始全局样本时为 NA，不能用分组 P99 的平均冒充全局 P99。')
    b1=next(r for r in runs if r['run_id'].startswith('20261203T171910'))
    b3=read('outputs/baseline/newton_metrics.json')
    report.append('B1、B2 与 B3 单列；B2 是离线参考成本，不参与在线 solver 速度排名。B3 这里运行的是默认奇异性补丁版本，未完成补丁关闭的完整扫域。')
    report.append(table(['Path','Precision / backend','Median ms or offline cost','P99 position','Max position','Invalid','Scope'],[
        ['B1 faithful midpoint','f64 CPU',b1['timing']['median'],b1['position']['p99'],b1['position']['max'],b1['invalid'],'standard'],
        ['B2 independent DOP853','f64 CPU',str(read('data/reference/development.json')['seconds'])+' s / 8 workers','NA','NA',0,'reference cache including tighter subset; not per-dispatch'],
        ['B3 published patched Newton','f32 GPU',float(np.median(b3['timing_ms'])),b3['position']['p99'],b3['position']['max'],b3['invalid'],'standard, diagnostic only']]))
    report.append('## 独立验证与保留方案\n\n`experiments/final_selection.json` 在 held-out 生成/评估前固定两档参数；之后只增加诊断与交付材料，没有算法调参。此表位置和时间使用新的 split；几何检验复用了开发集固定点，不能声称是新的 held-out 几何验证。独立多笔画诊断另列。')
    report.append(table(['Split','Method','N','GPU median ms','Speedup','P99 position','Max position','Invalid','Violations'],[[r['split'],r['method'],r['metrics']['position']['count'],r['metrics']['timing']['median'],r['decision']['speedup'],r['metrics']['position']['p99'],r['metrics']['position']['max'],r['metrics']['invalid'],len(r['decision']['violations'])]for r in final]))
    hg=read('experiments/heldout_geometry.json')
    report.append(f"补充独立 held-out 几何审计：每个新长度/分组/mask 固定选择 local_index=0/31/127/383，共 {hg['samples']} 点；沿用 v2 的独立参考有效性规则，其中 {hg['reliable']} 点可信、{hg['unreliable']} 点不作结构判决但保留原值。使用同输入 B0、相同 rho=.02 与已冻结 floor，两档均无额外违例/可信折叠。这是选择后的补充诊断，没有替换原门槛、筛选方案或重新调参。")
    report.append(table(['Method','Mask','Reliable N','P99 area','P99 reverse','Violations'],[[name,mask,s['n'],s['area']['p99'],s['reverse']['p99'],len(r['violations'])]for name,r in hg['methods'].items()for mask,s in r['stats'].items()]))
    report.append('## 实际工作负载和端到端代价\n\n统一 EGL context，5 次预热、15 次交替 device query，输出实际读取/消费，排除上传下载和编译。数据与 p10/p90 分布在 `gpu_workloads.json`。这些输入可能包含 B0 已知失效近轴点，输出 checksum 不要求相等；正确性由独立参考验证。共享主机使部分批次有明显时间漂移，单个比值不是跨机器保证。未用硬件 profiler 测寄存器/warp occupancy，不能把 CPU 步数当成 GPU 硬件计数。')
    report.append(table(['Workload','N','B0 median ms','Candidate median ms','Speedup'],[[r['workload'],r['n'],r['baseline_median_ms'],r['candidate_median_ms'],r['speedup']]for r in workloads]))
    report.append('离线 pipeline 包含 EGL context、着色器缓存/编译、buffer、采样、传输、GPU、回读、NPZ/PNG 编码及磁盘；不是交互编辑器帧率。frame_loop 排除分配/编译/编码。仍采用 5 次预热和 15 次交替重复。')
    report.append(table(['Scene','Resolution','spp','B0 pipeline median ms','Candidate pipeline median ms','Pipeline speedup','Frame loop speedup'],[[r['scene'],r['res'],r['spp'],float(np.median(r['pipeline_ms']['baseline'])),float(np.median(r['pipeline_ms']['bodyrk4_0.2'])),r['speedup'],r['frame_loop_speedup']]for r in scenes]))
    report.append('## 图像、复合和极端输入\n\n独立参考裁剪对照使用与 GPU 相同量化输入、同一固定 4 spp 的第一个采样点。有限笔画用 B2，混合图案的无限笔画用独立 f64 官方近似公式，因此不是无限笔画理论精确解。以下误差为世界坐标单位，复合没有唯一 ε。')
    report.append(table(['Scene','Crop','B0 P99','Candidate P99','B0 max','Candidate max'],[[r['scene'],r['crop_size'],r['baseline_error']['p99'],r['candidate_error']['p99'],r['baseline_error']['max'],r['candidate_error']['max']]for r in crops]))
    report.append('`image_comparison.json` 的 PSNR/SSIM 是候选与 B0 的差异，不是对真值的质量提升。差异图和独立参考误差图分别标注；高 spp 只验证采样趋稳，不能替代 ODE 真值。')
    report.append(table(['Method','Crop','spp comparison','Linear RGB MAE','Linear RGB RMSE','Max'],[[r['method'],r['scene'],str(r['spp']),r['linear_rgb_mae'],r['linear_rgb_rmse'],r['max']]for r in read('experiments/sampling_convergence.json')]))
    report.append('64→256 spp 尚有明显边界采样差异，因此补做 1024 spp。256→1024 的差异进一步下降，但高对比不连续边界仍有残差；1024 spp 也不作为精确颜色真值。')
    report.append('另用固定新种子的 32 点完成 20/100 笔画正反向序列。世界坐标误差；样本较小，不是罕见事件概率证明。遮罩参考本身不可逆，不能只与 1 比较或认为“更接近 B0 的 reverse”就更准确。')
    report.append(table(['Strokes','Mask','Method','P99 position vs B2','P99 reverse','B2 P99 reverse'],[[r['count'],r['masked'],name,m['position_error']['p99'],m['reverse_error']['p99'],r['reference_reverse']['p99']]for r in stress['composition']for name,m in r['methods'].items()]))
    report.append('207 条压力输入覆盖 ell=200/500、ε=1e-3/1/1e3、极小横向偏移与大平移。保留官方绝对 R² guard，理想模型和 guarded 模型分开。两档候选都无 NaN/Inf，但不能将这解释为理想模型准确：')
    report.append(table(['Method','Ideal P99 normalized','Ideal max','Guarded P99','Guarded max','Invalid'],[[name,m['ideal_error']['p99'],m['ideal_error']['max'],m['guard_error']['p99'],m['guard_error']['max'],m['invalid']]for name,m in stress['stress'].items()]))
    report.append('冻结参考中的 guarded 诊断表达式在极小尺度计算 A−1 时相消，极紧 atol 导致停滞；只在压力脚本增加独立稳定 RHS，并保留中断日志。理想 B2、所有标准 reference 与门槛没有更改。压力 guarded 结果为独立诊断，不是新的全域精度证明。输入先量化为 f32，无法恢复已丢失的世界坐标信息。')
    report.append('## 时间坐标实验与负结果\n\n独立二维 ODE、降维一维 ODE、求积/Brent 反演在 80 条交叉点上最大差约 1.23e-12。稳定的 y(h,x)、轴线对数求根和远场 delay 诊断见 `derivation.md`。这些数学工具以及该流的共轭解已有先例，不作新颖性主张。\n\n通用表域 x∈[−256,256]、|h|∈[1e−8,128]，不读 benchmark 真值。线性 T 与其反演使用同一单调插值；三次表加入解析 1/V 端点导数和单调 limiter。所有必要 fallback 都在线计时。')
    rr=[]
    for r in lut:
        name=r['method'];fc=next(x for x in fallback if x['method']==name);info=r.get('table',read('data/lut/time_cubic_256.json'));pre=info.get('precompute_seconds',read('data/lut/time_256.json')['precompute_seconds']+info.get('extra_precompute_seconds',0))
        rr.append([name,info['bytes_online'],pre,fc['fallback_count'],fc['fallback_fraction'],fc['full']['median_ms'],fc['fallback_subset']['median_ms'],fc['nonfallback_subset']['median_ms'],len(r['decision']['violations'])])
    report.append(table(['Method','Bytes','Offline seconds','Fallback count /3072','Fraction','Full median ms','Fallback subset ms','Other subset ms','Violated constraints'],rr))
    report.append('上述时间分解是完整 solver 在已分区输入上再次测量，包含各自调用成本，不能简单相加当作逐指令 profile。线性/三次回退为 bodyrk4_0.1；混合预筛选回退为 bodyrk4_0.2，其余超域仍按三次内部规则。三次与混合已检查，较高 CPU 吞吐无法抵消短/远场及导数误差，均拒绝进入 GPU 晋级。')
    td=read('experiments/time_coordinate_diagnostics.json')['R4_01']
    report.append(table(['Interpolation','Samples','P99 |j−1|','P99 area error','Max |det−j0/j1|'],[[r['method'],r['samples'],r['j_error']['p99'],r['area_error']['p99'],r['det_ratio_residual']['max']]for r in td]))
    report.append('此关系诊断用存储的 f32 系数做 f64 计算，排除轴线/回退；不能外推成完整 f32 程序的面积证明。三次降低导数误差，但仍不满足全体分组准确性。相同 T 的理论互逆/半群在固定 h 的精确求逆下成立，float32 重建 h、求根终止和 fallback 切换会破坏它；本轮未通过所有区域的统一结构保证。')
    report.append('''## 研究问题逐项回答

1. **复现了什么？** 固定源码核、默认 midpoint、RDF、无限笔画及 Nonpareil/GelGit/TriWave、逆序复合、CPU/GPU、独立参考与重建场景。交互 Demo、逐 Figure 参数和 B3 补丁开关全扫仍 PARTIAL。
2. **瓶颈在哪？** 长笔画/近轴需要更多步，世界坐标 f32 还会粘滞；B0 最大归一化误差约 82.61。排序/混合批次改变实际性能，不能仅凭单点步数宣称 GPU 瓶颈。图见 baseline_error_steps 和 workload 图。
3. **普通 RK 能解释收益吗？** 能。仅世界坐标 RK4 或 midpoint 调参不够；稳定 body RHS 加普通 RK4 是本轮最有效方案。没有证据显示查表/不变量投影优于这个强基线。
4. **不变量与 T 是否验证？** 已用二维参考、一维 ODE 和独立求积交叉核实；中心、轴线、近轴、超域需专用处理。存在性和共轭构造已经发表。
5. **降维是否真的加速？** 通用 LUT 的 CPU quick 可约 2.5–2.8×，但错误门槛失败；独立求积/一维 ODE用于正确性校验，没有生产 GPU 加速结论。
6. **单调/互逆/面积如何？** 表行和凸插值保持 T 的单调性，反演相同函数；仍有 h 插值、f32 相消、导数误差和 fallback 接缝。j 比值关系成立的诊断不意味着 j≈1，线性/三次均被拒绝。
7. **失败与 fallback？** 标准候选均无无效输出；线性表约 7.55% 回退，混合约 61.59%，成本全部计入。极端官方 guard 与理想流明显分离，100 笔画仍可能放大舍入误差。
8. **遮罩影响多大？** 正常 G0/G3 独立参考无遮罩 area P99≈8.28e−9，官方遮罩后≈.01707；masked reverse 也非零。100 笔画 masked 参考 reverse P99≈.4154。此时模型局部化误差可淹没单步积分改进。
9. **真实图案端到端收益？** 独立裁剪坐标误差明显降低，但当前 offline pipeline 收益只有约 1.00–1.05×。最终 RK4 无 LUT 预计算；失败表的离线成本与内存已列，尚无证据证明值得在生产中使用。
10. **下一轮方向？** 停止无目标 LUT 调参，保留简单稳定 RK4 和负结果。若科学目标是守恒的局部笔刷，优先研究流函数层面的紧支撑无散度局部化；若目标是应用速度，应先对采样、传输、复合和编码做端到端 profile。二者属于下一轮，本轮没有实施新核。

## 消融、预算和仍未完成的范围

实测对照覆盖世界坐标 vs 稳定笔刷坐标、midpoint vs RK4/Ralston、加入/移除不变量投影、二维参考 vs 一维 ODE/求积、线性 vs 导数约束三次、固定 mask 开关、fallback 和 short/long/near-axis/far-field 分组。没有机械执行所有可选算法：RK23、隐式 midpoint、有理/AAA 逼近和等内存三维流图未实现；未声称这些方法无效。正文 PDF 阅读范围明确记录，没有把下载全文等同于通读。

预算按任务书允许的参数 sweep 分组：midpoint、RK4、Ralston、body-midpoint、body-RK4、projection、线性 LUT、三次 LUT、混合 LUT，共 9 组；6+4+4+4+4+2+3+1+1=29 个唯一配置。v1→v2 复评、GPU 晋级和 R5 验证不算新假设。原 hypotheses 中曾写“连续三配置”，实际执行采用任务书允许的完整 sweep 为一组；这是执行措辞偏差，已如实记录，未隐去失败配置。未超过 24 组上限，且三类 T 尝试均失败后结束该方向。

共享 GPU 的时间方差、仅 32 点的独立复合验证、未逐点认证的参考解、强拉伸处有限差分有效域，以及少量候选运行仅保存共享 stdout 而非每目录独立原始 stdout，都是复现材料的限制。`provenance_index.json` 是交付时生成的索引，不伪装成当时的日志；Git SHA 是开跑 HEAD，未提交新增源码另以最终 tag 与 source_snapshot 固定。

## 交付和复核

`README.md` 给出实际运行命令。`experiments/results.tsv` 保留失败/旧框架记录，未测数据用 NA。所有图、浮点场、输入、参考缓存留在远程 outputs/data，Git 跟踪源码、参数、JSON 与日志；大二进制不提交但纳入 artifact_inventory。没有推送远端，没有安装系统依赖，没有更改其他用户进程。

最终测试：22 passed，1 个 SciPy 极长轴线内部误差范数 underflow/invalid divide warning；结果与独立轴线检查通过。冻结文件最终 SHA256 校验应与交付日志一致。最终提交/tag 记录在交付消息中。
''')
    report.append('补充环境验证：从不继承系统包的全新 venv 安装锁定依赖，PyYAML 5.4.1 源码构建使用 `build-constraints.txt` 中的 Cython<3 约束；再次通过全部 22 测试和真实候选 GPU dispatch。日志为 `clean_environment_install.log`、`pytest_clean_environment.log`、`clean_gpu_smoke.log`。')
    (ROOT/'docs/research_report.md').write_text('\n\n'.join(report))
    # Comparable panels, never mixing CPU time with GPU time.
    fig1,axs=plt.subplots(1,2,figsize=(12,4.5))
    for r in integ:
        m=lookup[r['run_id']]['quick'];ok=r['status'].startswith('KEEP')
        axs[0].scatter(m['timing']['median'],m['position']['p99'],c='#138a72'if ok else'#b9bdc7',marker='o'if ok else'x')
        if r['method']in ['bodyrk4_0.1','bodyrk4_0.2','midpoint_0.1','rk4_0.2']:axs[0].annotate(r['method'],(m['timing']['median'],m['position']['p99']),fontsize=7)
    for r in lut:
        m=r['quick'];axs[0].scatter(m['timing']['median'],m['position']['p99'],marker='x',color='#c04444');axs[0].annotate(r['method'],(m['timing']['median'],m['position']['p99']),fontsize=6,xytext=(2,-10 if r['method']=='lutcubic256'else 4),textcoords='offset points')
    axs[0].set(xscale='log',yscale='log',xlabel='CPU median ms / 3072 inputs',ylabel='P99 normalized position error',title='Development quick: accuracy vs cost')
    for r in [{'method':'B0','standard':baseline}]+[r for r in gpu if 'standard'in r]:
        m=r['standard'];axs[1].scatter(m['timing']['median'],m['position']['p99']);axs[1].annotate(r['method'],(m['timing']['median'],m['position']['p99']),fontsize=8,ha='right'if r['method']=='bodyrk4_0.1'else'left',xytext=(-4 if r['method']=='bodyrk4_0.1'else 2,5),textcoords='offset points')
    axs[1].set(yscale='log',xlabel='GPU median ms / 24576 inputs',ylabel='P99 normalized position error',title='Development standard: GPU finalists')
    for ax in axs:ax.grid(alpha=.2)
    fig1.tight_layout();fig1.savefig(fig/'round1_pareto.png',dpi=180);plt.close(fig1)
    f,axs=plt.subplots(1,2,figsize=(12,4.3))
    names=list(dict.fromkeys(r['workload']for r in workloads))
    for n in [65536,262144,1048576]:axs[0].plot(names,[next(r['speedup']for r in workloads if r['workload']==s and r['n']==n)for s in names],'-o',label=f'N={n}')
    axs[0].axhline(1,color='black',ls=':');axs[0].set(ylabel='Speedup vs B0',title='GPU kernel: same-context measurements');axs[0].tick_params(axis='x',rotation=25);axs[0].legend(fontsize=8)
    for s in ['birdwing','random100']:axs[1].plot([r['spp']for r in scenes if r['scene']==s],[r['speedup']for r in scenes if r['scene']==s],'-o',label=s)
    axs[1].axhline(1,color='black',ls=':');axs[1].set(xlabel='Samples per pixel',ylabel='Pipeline speedup vs B0',title='Full offline render call, 512 x 512',ylim=(.95,1.15));axs[1].legend()
    f.tight_layout();f.savefig(fig/'round1_performance.png',dpi=180);plt.close(f)
    f,axs=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(len(crops));axs[0].bar(x-.17,[r['baseline_error']['p99']for r in crops],.34,label='B0');axs[0].bar(x+.17,[r['candidate_error']['p99']for r in crops],.34,label='bodyrk4_0.2');axs[0].set(xticks=x,xticklabels=[r['scene']for r in crops],yscale='log',ylabel='P99 world-coordinate error',title='Independent reference crop');axs[0].legend()
    for name,m in [('B0',baseline)]+[(r['method'],r['standard'])for r in gpu if 'standard'in r]:axs[1].plot([0,1],[geom(m,i)['area_p99']for i in [0,1]],'-o',label=name)
    axs[1].set(xticks=[0,1],xticklabels=['Unmasked','Official mask'],yscale='log',ylabel='P99 |det J - 1|',title='Fixed reliable geometry subset');axs[1].legend(fontsize=8);f.tight_layout();f.savefig(fig/'round1_accuracy_structure.png',dpi=180);plt.close(f)
    # Images with explicit scales and truth/difference distinctions.
    for scene in ['single','cross','nonpareil','birdwing','random20','random100','zoom']:
        a=np.load(ROOT/f'outputs/baseline/{scene}-512-4spp/fields.npz');b=np.load(ROOT/f'outputs/best/{scene}-512-4spp/fields.npz');delta=np.linalg.norm(a['first_sample_field'][...,:2]-b['first_sample_field'][...,:2],axis=-1)
        f,ax=plt.subplots(figsize=(5,4));im=ax.imshow(np.maximum(delta,1e-10),norm=LogNorm(vmin=1e-10,vmax=max(1e-9,float(delta.max()))),cmap='magma');ax.set_title(scene+': coordinate difference vs B0');f.colorbar(im,ax=ax,label='world units (not error vs truth)');f.tight_layout();f.savefig(ROOT/f'outputs/best/{scene}-512-4spp/coordinate_difference.png',dpi=130);plt.close(f)
    for r in crops:
        z=np.load(ROOT/f"outputs/reference/{r['scene']}/crop.npz");f,axs=plt.subplots(1,2,figsize=(8,3.5));vmax=max(float(z['baseline_error'].max()),float(z['candidate_error'].max()),1e-9)
        for ax,key,label in zip(axs,['baseline_error','candidate_error'],['Official B0','bodyrk4_0.2']):im=ax.imshow(np.maximum(z[key],1e-10),norm=LogNorm(vmin=1e-10,vmax=vmax),cmap='magma');ax.set_title(label)
        f.suptitle(r['scene']+': error vs independent reference (world units)');f.colorbar(im,ax=axs.ravel().tolist(),shrink=.8);f.savefig(ROOT/f"outputs/reference/{r['scene']}/coordinate_error.png",dpi=150);plt.close(f)
    f,axs=plt.subplots(2,3,figsize=(12,8))
    for col,scene in enumerate(['single','birdwing','random100']):
        for row,method in enumerate(['baseline','best']):axs[row,col].imshow(plt.imread(ROOT/f'outputs/{method}/{scene}-512-4spp/image.png'));axs[row,col].set_title(scene+' / '+('B0'if method=='baseline'else'bodyrk4_0.2'));axs[row,col].axis('off')
    f.suptitle('Official-library reconstructions, identical 512 x 512 / 4 spp');f.tight_layout();f.savefig(fig/'round1_gallery.png',dpi=160);plt.close(f)
    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for folder in ['mixwell/candidates','scripts','candidate_tests']for p in (ROOT/folder).rglob('*')if p.is_file()and p.suffix in ['.py','.cpp','.glsl']}
    (ROOT/'experiments/source_snapshot.json').write_text(json.dumps(dict(assembled_utc=datetime.now(timezone.utc).isoformat(),starting_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),upstream_sha=upstream,benchmark_sha=manifest,files=source),indent=2))
    verify_frozen();print(json.dumps(dict(ledger_rows=len(rows),group_rows=len(groups),frozen_files_verified=len(read('configs/frozen_manifest.json')['files']),report='docs/research_report.md')))

if __name__=='__main__':main()
