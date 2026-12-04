"""Export measured evidence, plots and a Chinese report; never adjust a candidate."""
import csv,json,hashlib,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from round2 import ROOT
from round2.kernels.spec import spec,radial,velocity_world,signature
from round2.bench.metrics import distribution

def read(name):return json.loads((ROOT/'experiments'/name).read_text())
def fmt(x):return 'NA' if x is None else f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x)
def cell(x):return json.dumps(x,ensure_ascii=False,sort_keys=True) if isinstance(x,(dict,list)) else fmt(x)
def table(rows,keys):return '|'+ '|'.join(keys)+'|\n|'+'|'.join(['---']*len(keys))+'|\n'+'\n'.join('|'+ '|'.join(cell(r.get(k)).replace('|','/') for k in keys)+'|' for r in rows)
def savefig(name):plt.tight_layout();plt.savefig(ROOT/'outputs/figures'/name,dpi=160,bbox_inches='tight');plt.close()

def export():
    fields=['run_id','hypothesis','kernel','params','Rc','R0','solver','backend','dtype','suite','split','mask','reference_id','runtime_seconds','E_solver_p99','E_solver_max','E_behavior','area_p99','reverse_p99','invariant_p99','Mplus','Mminus','D_neg','mixing','outside_leakage','invalid','fallback','precompute_seconds','memory_bytes','status','reason','commit','framework_version'];rows=[];groups=[]
    for folder,version in [('runs',3),('archive_v2/runs',2)]:
        for path in sorted((ROOT/'experiments'/folder).glob('*/metrics.json')):
            r=json.loads(path.read_text());s=r['kernel'];g=r.get('geometry',{});row={k:'NA' for k in fields};row.update(run_id=('v2:' if version==2 else '')+r['run_id'],hypothesis=r['hypothesis'],kernel=s['family'],params=s,Rc=s['rc'],R0=s['r0'],solver=f'RK4 alpha={r["alpha"]} E{r["events"]}' if r['solver']==0 else f'implicit midpoint dt={r["alpha"]}',backend=r['backend'],dtype=r['dtype'],suite=r['suite'],split=r['split'],mask=False,reference_id=r['reference']['key'],runtime_seconds=r['runtime_seconds'],E_solver_p99=r['error_solver'].get('p99'),E_solver_max=r['error_solver'].get('max'),area_p99=g.get('area',{}).get('p99'),reverse_p99=g.get('reverse',{}).get('p99'),invariant_p99=g.get('invariant',{}).get('p99'),outside_leakage=r['outside_leakage'].get('max'),invalid=r['error_solver']['invalid'],fallback=r['fallback'],precompute_seconds=r['reference']['seconds'],memory_bytes=(path.parent/'raw.npz').stat().st_size,status=r['status'] if version==3 else 'SUPERSEDED_GEOMETRY_V2',reason='Position gate only; consult final selection for full local gates.' if 'geometry' in r else 'C02 design challenge rejected; structural reference UNRESOLVED.',commit=r['commit'],framework_version=version);rows.append(row)
            physical={k:v for k,v in s.items() if k not in ('coordinates','compensated')}
            for sid in [signature(s),signature(physical)]:
                bp=ROOT/'experiments'/f'behavior-{sid}-{r["suite"]}-{r["split"]}.json'
                if bp.exists():
                    bb=json.loads(bp.read_text());row['E_behavior']={'ideal_p99':bb['versus_original_ideal']['p99'],'masked_p99':bb['versus_original_displacement_mask']['p99']};break
            for g in json.loads((path.parent/'grouped.json').read_text()):groups.append(dict(run_id=row['run_id'],framework_version=version,metric='solver_position',group='region_length',radius_bin='all',**g))
            if version==3:
                raw=np.load(path.parent/'raw.npz');eps=raw['cases'][:,2];err=raw['error']
                for lo,hi in [(0,.01),(.01,.1),(.1,1),(1,10),(10,100),(100,np.inf)]:
                    take=(eps>=lo)&(eps<hi)
                    if np.any(take):groups.append(dict(run_id=row['run_id'],framework_version=version,metric='solver_position',group='radius_descriptive_only',region='all',length='all',radius_bin=f'[{lo},{hi})',**distribution(err[take])))
    for i,r in enumerate(read('design_search.json')['rows']):
        s=r['kernel'];row={k:'NA' for k in fields};row.update(run_id=f'design-{i:03}',hypothesis='D04' if s['family']=='bernstein' else 'C04',kernel=s['family'],params=s,Rc=s['rc'],R0=s['r0'],backend='numpy quadrature',dtype='float64',suite='design',split='development',mask=False,E_behavior=r['core_error'],Mplus=r['Mplus'],Mminus=r['Mminus'],D_neg=r['negative_peak'],status='KEEP_DESIGN_SCREEN' if r['feasible'] and r['improves'] else 'REJECT_DESIGN_CHALLENGE',reason='Frozen noninferiority, M+ floor and >=10% core/energy improvement; not a full solver acceptance.',framework_version=3);rows.append(row)
    for i,r in enumerate(read('performance.json')['throughput']):
        row={k:'NA' for k in fields};row.update(run_id=f'gpu-profile-{i:03}',hypothesis='F03',kernel=r['method'],params=r.get('kernel'),solver=f'alpha={r["alpha"]} E{r["events"]}',backend='GPU timer query',dtype='float32 (optional fp64 coordinate transform)',suite=r['workload'],runtime_seconds=r['device_ms']['median']/1000,memory_bytes=r['n']*48,status='MEASURED',reason='Same context/persistent buffers, 5 warmups and 15 alternating rounds; full quantiles in performance.json.',framework_version=3);rows.append(row)
    seq=read('sequences.json')+(read('precision_sequences.json') if (ROOT/'experiments/precision_sequences.json').exists() else [])
    for i,r in enumerate(seq):
        row={k:'NA' for k in fields};row.update(run_id=f'sequence-{i:03}',hypothesis='F01',kernel=r['method'],params=r.get('kernel'),backend='GPU',dtype='float32 world state',suite=r['family'],split=f'seed={r["seed"]}, count={r["count"]}',reverse_p99=r['reverse']['p99'],E_solver_p99=(r.get('reference') or {}).get('error',{}).get('p99'),status='MEASURED_LONG_SEQUENCE',reason='World units. Same-model reference subset is explicitly recorded; not all points independently referenced.',framework_version=3);rows.append(row)
    with (ROOT/'experiments/results.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n',restval='NA');w.writeheader();w.writerows({k:cell(v) for k,v in r.items()} for r in rows)
    keys=['run_id','framework_version','metric','group','region','length','radius_bin','n','invalid','mean','rmse','p50','p95','p99','max','worst_index']
    with (ROOT/'experiments/grouped_results.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n',restval='NA',extrasaction='ignore');w.writeheader();w.writerows(groups)
    return rows,seq

def plots(seq):
    out=ROOT/'outputs/figures';out.mkdir(parents=True,exist_ok=True);design=read('design_search.json');best=design['provisional_kernel'];cons=read('conservation.json')
    colors={'quintic':'#0072B2','wendland':'#009E73','bernstein':'#D55E00'}
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    rr=np.linspace(0,10,500)
    for s in [spec(),spec('wendland'),best]:
        f,_=radial(rr,s);ax[0].plot(rr,f,label=s['family'],color=colors[s['family']])
        val=next(v for v in design['validation'] if v['kernel']==s);h=np.array(val['moments']['h']);d=np.array(val['moments']['D']);take=h>=1e-5;ax[1].plot(h[take],d[take],label=s['family'],color=colors[s['family']])
    ax[0].set(xlabel='R',ylabel='f(R)',title='Same support, different center behavior');ax[0].legend();ax[1].set(xlabel='h',ylabel='Full-crossing D(h)',xscale='log',xlim=(1e-5,10),title='Positive drift requires compensation');ax[1].set_yscale('symlog',linthresh=.1);ax[1].axhline(0,color='gray',lw=.6)
    for row in design['rows']:
        if row['kernel']['rc']==10 and row['core_error']<.05:ax[2].scatter(row['core_error'],row['negative_energy'],c='#0072B2' if row['feasible'] else '#999999',s=18,alpha=.6)
    for label,val in [('C1',design['validation'][0]),('Selected design',design['validation'][-1])]:ax[2].scatter(val['core_error'],val['moments']['negative_energy'],marker='*',s=150,label=label)
    ax[2].set(xlabel='Core drift error (log-h weighted)',ylabel='Negative-drift energy',title='Bounded design search, Rc=10');ax[2].legend();savefig('kernel_design.png')
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    styles={'official_mask':('#888888','--'),'original_unmasked':('#111111','-.'),'quintic':('#0072B2','-'),'best':('#E69F00',':'),'best_robust':('#D55E00','-')}
    for ax,fam in zip(axes.ravel(),['sparse','cluster','cross','overlap','reversal','near_axis']):
        for name,(color,ls) in styles.items():
            values=[]
            for count in [20,100,500,1000]:
                v=[r['reverse']['p99'] for r in seq if r['family']==fam and r['method']==name and r['count']==count];values.append(np.median(v) if v else np.nan)
            ax.plot([20,100,500,1000],np.maximum(values,1e-9),label=name,color=color,ls=ls,marker='.')
        ax.set(xscale='log',yscale='log',title=fam,xlabel='Number of strokes',ylabel='Reverse P99 (world units)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);savefig('composition.png')
    perf=read('performance.json');fig,axes=plt.subplots(1,2,figsize=(14,4))
    for name in ['official_mask','body01','quintic_naive','quintic_exit','best','best_robust']:
        vals=[next((r['device_ms']['median'] for r in perf['throughput'] if r['n']==262144 and r['workload']==w and r['method']==name),np.nan) for w in ['active','mixed_lengths','compact_mixed','spatial_sorted','spatial_shuffled','near_axis']]
        axes[0].plot(range(6),vals,marker='.',label=name)
    axes[0].set_xticks(range(6),['active','mixed','compact','sorted','shuffled','axis'],rotation=25);axes[0].set(yscale='log',ylabel='Device ms, 262144 samples',title='Same-context alternating timing');axes[0].legend(fontsize=7)
    for name in ['official_mask','body01','quintic','best','best_robust']:
        vals=[next((r['persistent_frame_ms']['median'] for r in perf['frames'] if r['width']==1920 and r['spp']==spp and r['method']==name),np.nan) for spp in [1,4,16]];axes[1].plot([1,4,16],vals,marker='.',label=name)
    axes[1].set(xscale='log',yscale='log',xlabel='Samples per pixel',ylabel='Persistent frame ms',title='1080p single stroke, includes readback');axes[1].legend(fontsize=7);savefig('performance.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for name in ['quintic','wendland','bernstein']:
        rows=cons[name]['moments'];axes[0].loglog([r['nh'] for r in rows],np.maximum([abs(r['zero_moment']) for r in rows],1e-15),'.-',label=name)
    axes[0].set(xlabel='h quadrature nodes',ylabel='Absolute zero-moment residual',title='Independent compensation identity');axes[0].legend()
    mb=read('mask_boundary.json')
    for name in ['ideal','ideal_mask','quintic','wendland','bernstein']:
        rows=[r for r in mb if r['method']==name];axes[1].loglog([r['n'] for r in rows],np.maximum([abs(r['relative_area_error']) for r in rows],1e-15),'.-',label=name)
    axes[1].set(xlabel='Boundary samples',ylabel='Relative area error',title='Closed region crossing mask seam');axes[1].legend(fontsize=7)
    mass=read('color_mass.json')
    for name in ['official_mask','original_unmasked','quintic','best','best_robust']:
        rows=[r for r in mass if r['method']==name and r['count']==1000];axes[2].loglog([r['res']**2*r['spp'] for r in rows],np.maximum([np.max(abs(np.array(r['relative_error']))) for r in rows],1e-8),'.-',label=name)
    axes[2].set(xlabel='Padded-domain samples',ylabel='Max relative color-mass error',title='1000 clustered strokes');axes[2].legend(fontsize=7);savefig('conservation.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4));x=np.linspace(-11,11,32);X,Y=np.meshgrid(x,x);q=np.stack([X,Y],axis=-1)
    for ax,s in zip(axes,[spec(),spec('wendland'),best]):
        u=velocity_world(q,s);speed=np.linalg.norm(u,axis=-1);ax.quiver(X,Y,u[:,:,0],u[:,:,1],speed,cmap='viridis',angles='xy',scale_units='xy',scale=.3,clim=(0,1));ax.add_patch(plt.Circle((0,0),10,fill=False,color='gray'));ax.set(aspect='equal',title=s['family'],xlabel='x',ylabel='y')
    savefig('velocity_fields.png')
    methods=['official_mask','original_unmasked','quintic','best','best_robust'];fig,axes=plt.subplots(3,len(methods),figsize=(15,9))
    for i,scene in enumerate(['birdwing','random100','zoom']):
        for j,method in enumerate(methods):
            p=ROOT/'outputs/images'/f'{scene}-{method}-512x512-16spp'/'image.png'
            if p.exists():axes[i,j].imshow(plt.imread(p))
            axes[i,j].axis('off');axes[i,j].set_title(f'{scene}: {method}',fontsize=8)
    savefig('gallery.png')

def report(seq):
    selection=read('final_selection.json');assessment=read('final_assessment.json');design=read('design_search.json');cons=read('conservation.json');perf=read('performance.json');precision=read('precision.json');guard=read('guard.json');diag=read('diagnostics.json');kernel=selection['kernel'];sig=signature(kernel)
    selected_run=read(f'runs/{sig}-a0.1-e2-s0-gpu-standard-validation/metrics.json');baseline=read('runs/2d0cb614b2ca0c26-a0.1-e2-s0-gpu-standard-validation/metrics.json');newmom=cons['bernstein']['moments'][-1];c1mom=cons['quintic']['moments'][-1]
    values=[]
    for family in ['quintic','wendland','bernstein']:
        r=cons[family]['moments'][-1];values.append(dict(model=family,Mplus=r['Mplus'],Mminus=r['Mminus'],zero=r['zero_moment'],negative_peak=r['negative_peak'],negative_energy=r['negative_energy']))
    numerics=[]
    for p in sorted((ROOT/'experiments/runs').glob('*gpu-standard-validation/metrics.json')):
        r=json.loads(p.read_text());g=r.get('geometry',{});numerics.append(dict(kernel=r['kernel']['family']+(' robust' if r['kernel'].get('coordinates') else ''),E=r['events'],P99=r['error_solver']['p99'],max=r['error_solver']['max'],area_P99=g.get('area',{}).get('p99'),trusted=f'{g.get("trusted_count")}/{g.get("n")}',reverse_P99=g.get('reverse',{}).get('p99'),position_status=r['status']))
    speed=[]
    for w in ['active','mixed_lengths','compact_mixed','spatial_sorted','spatial_shuffled','near_axis']:
        rows={r['method']:r for r in perf['throughput'] if r['n']==262144 and r['workload']==w}
        speed.append(dict(workload=w,C1_naive_ms=rows['quintic_naive']['device_ms']['median'],C1_E2_ms=rows['quintic_exit']['device_ms']['median'],C1_speedup=rows['quintic_naive']['device_ms']['median']/rows['quintic_exit']['device_ms']['median'],robust_speedup=rows['best_robust_naive']['device_ms']['median']/rows['best_robust']['device_ms']['median'] if 'best_robust' in rows else None))
    seqsummary=[]
    for fam in ['sparse','cluster','cross','overlap','reversal','near_axis']:
        row=dict(family=fam)
        for name in ['official_mask','original_unmasked','quintic','best','best_robust']:
            vals=[r['reverse']['p99'] for r in seq if r['family']==fam and r['count']==1000 and r['method']==name];row[name]=float(np.median(vals)) if vals else None
        seqsummary.append(row)
    mb=[r for r in read('mask_boundary.json') if r['n']==32768];mass=[r for r in read('color_mass.json') if r['count']==1000 and r['res']==1024 and r['spp']==16]
    sample=[dict(method=r['method'],mass_max_relative_error=float(max(abs(np.array(r['relative_error']))))) for r in mass]
    refined=read('conservation_refined.json');finite=[]
    for name in ['quintic','wendland','bernstein']:
        rr=refined[name]['finite_integral'][-1];aa=refined[name]['adaptive_boundary'][-1];finite.append(dict(model=name,finite_zero_x=rr['integral'][0],positive=rr['positive'],negative=rr['negative'],adaptive_stop=aa['stop_reason'],adaptive_length=aa['length'],adaptive_area_error=aa['relative_area_error']))
    hardgates=[dict(kernel=r['kernel'],passed=r['gate']['passed'],reasons=r['gate']['reasons']) for r in selection['candidate_gates']]
    convergence=[dict(kernel=r['kernel']['family'],split=r['split'],n=r['n'],max=r['error']['max']) for r in read('reference_convergence.json')]
    imagecheck=[dict(spp=r['spp'],n=r['position_error']['n'],PSNR=r['solver_image_comparison']['psnr'],global_SSIM=r['solver_image_comparison']['global_ssim'],position_p99=r['position_error']['p99'],position_max=r['position_error']['max']) for r in read('precision_artifacts.json')['images']]
    hr=read(f'runs/{assessment["position_run"]}/metrics.json');failurediag=read('heldout_failure_diagnostics.json')
    midpoint=[]
    for p in sorted((ROOT/'experiments/runs').glob('*/metrics.json')):
        r=json.loads(p.read_text())
        if r['solver']==1:midpoint.append(dict(alpha=r['alpha'],position_p99=r['error_solver']['p99'],status=r['status'],fallback=r['fallback'],seconds=r['runtime_seconds']))
    report=f'''# 第二轮研究报告：紧支撑与守恒流体笔刷

## 摘要与结论

本轮在独立 `research/round2` 分支完成有界研究，首轮冻结产物保持不变。
新连续核由流函数构造，具有严格有限支撑和连续流的面积保持性质；
这些性质不等于 float32 离散映射的严格守恒。简单五次核是有效基线，
Wendland 是已有 DFK 构造且中心行为显著不同。

同 Rc=10、R0=5，69 个预注册配置中选出的二阶 Bernstein 权重为
`{design['provisional_kernel']['a']}`。独立验证的核心漂移误差相对 C1
降低 **{selection['design_gate']['core_gain']*100:.3f}%**，负补偿能量降低
**{(1-newmom['negative_energy']/c1mom['negative_energy'])*100:.3f}%**，
核心闭合边界长度比为 **{selection['design_gate']['boundary_length_ratio']:.6f}**。
这是一项模型设计指标的有限 Pareto 改善，不是全局最优性证明，也不代表图像质量改善同样百分比。
**完整算法没有通过全部硬门槛**：Bernstein 方案在开发集恢复误差非劣门槛失败，
所有备选在支撑边界附近有极小的非零泄漏；严格零泄漏要求仍判失败。
E2 退出定位在六类 262144 点负载均慢于同模型朴素 RK4，1.5x 挑战失败。
各项接受/拒绝状态见 [决策审计](../experiments/decisions.json) 和
[失败记录](../experiments/failures.md)。

最终仅锁定简单 C1 为诊断回退，并未晋级为通过全部要求的新方法：
`{kernel}`、RK4 alpha=.1、E2。局部开发/验证硬门槛：
**{selection['local_hard_gate_passed']}**。一次新 heldout 的位置状态为
**{assessment['position_status']}**，P99={fmt(assessment['error']['p99'])}，
max={fmt(assessment['error']['max'])}（均除以 eps）。留出集完整局部门槛：
**{assessment['heldout_local_hard_gate_passed']}**。没有在 heldout 后改参数。
新方向下的近轴和停滞区域出现数量级更大的误差，故本轮不能交付一个
已验证可泛化的新求解器；下面的设计改善、连续证明均不抵消这个失败。
1000 次密集/近轴复合仍可有严重恢复误差，不能宣称全域、任意长度守恒或实时加速。

## 1. 继承、环境与协议

首轮 44 项冻结哈希通过，原测试 22 passed。B0/.2/.1 的继承 GPU P99
分别为 .0699504/.000206179/.0000149922，与首轮报告一致。
第二轮独立数学与精度测试为 15 passed。环境为 Python 3.10.12、
RTX A6000、EGL OpenGL 4.3，具体版本及共享负载见 environment.json。
所有下载走工作站转发到服务器 127.0.0.1:17891 的代理，没有系统安装。

开发/验证各 22528、新 heldout 24640 条，quick 2816；独立种子
202612041/42/43。按长度、11 个区域和半径报告，不只看 pooled P99。
参考读取与 GPU 相同的 float32 量化输入；输入量化误差另测。
先完成 C1/C3 pilot，再冻结数据、参考、标准与场景。候选搜索不超过
24 组主假设预算；69 配置是有限网格/Dirichlet 筛选，非无界优化。

框架修正全部保留：pilot 的 h 求根括区；正式搜索前补全 manifest v2；
有限位移积分漏后端 cap 的旧输出废弃；v3 用独立变分参考认定有限差分
可信域并重测所有晋级方法。C02 结构参考异常耗时后停止该已被设计目标
淘汰的分支，标为 UNRESOLVED，不把缺失当通过。
见 [修正记录](../experiments/framework_corrections.md)、
[独立反例](../experiments/geometry_v2_defect_evidence.json) 和 archive_v2/。

## 2. Guard、稳定算术与尺度

实数算术下 vg=beta v0，beta=R/sqrt(max(R²,g))，g=1e-20/eps²。
guard 内 div vg=-x/(sqrt(g)*sqrt(1+R²))，外部为零；保留非零点轨道但
改变计时、不可压缩性及尺度一致性。中心按 Lipschitz/弱散度处理，不指定经典 Jacobian。
公式通过原始矩阵表达式和独立导数核对。

body 直接求 1-f、世界漂移单独累计能去除数值消减；固定同一 RK4 的
世界更新实验在平移 1e6 时可产生约 .4–.6 的漂移误差，稳定 body 路径
约 1e-7。它不能恢复已经丢失的输入低位。GPU 次正规数探针结果为
`{guard['ftz_probe']}`，仅对该操作/编译路径有效。

guard_gpu.json 另外保存实际 GPU 的 A0 world midpoint、A1 两档 Body RK4、
stable guarded/ideal 消融，对相同量化输入分别比较 guarded 与 ideal 参考。
这不是把 guarded 结果的差异全部算作求解误差。

F04 在 heldout 前登记三种算术消融。组合方案保留 float32 内核，
只对坐标变换使用 float64，并补偿累计时间和漂移。已有旋转长笔画压力集
最大误差：{', '.join(fmt(r['stress']['max']) for r in precision['rows'])}，
依次对应坐标双精度、仅补偿、组合。仅补偿仍受坐标消减/FMA 差异影响，
不能单独作为极端域修复。原始日志及 worst input 均保留。

## 3. 数学守恒、独立参考与补偿

psi=yf、h=y(1-f)、v=(-h_y,h_x)，紧支撑单调 f 给出无散度场。
精确流唯一、可逆且几乎处处面积保持；cusp 的经典导数在中心不适用。
有限支撑映射的零总位移是保测换元恒等式，不是新定理。
完整穿越 D(h)=∫(1/V-1)dx，dh=Vdy，故 ∫Ddh=∫∫u_x dxdy=0。
绝对可积性由有界紧支撑速度保证，轴线是零测集，不错误交换无限极限。
因此 M+=M-，固定负区宽度 W 时峰值≥M-/W、能量≥M-²/W。
完整推导与条件见 [derivation.md](derivation.md)。

独立参考是标量 float64 DOP853；cutoff 用不完全 beta 积分，不调用
候选 C++/GLSL。pilot 收紧容差的最大差异约 1.2e-10；轴线时间求积、
h 反演+QUADPACK 和解析变分方程独立交叉验证。
开发/验证的额外收紧检查覆盖每个模型每个 split 的 107 个分层点：

{table(convergence,['kernel','split','n','max'])}

下表为加密到 512 个 h 节点、768 个 x 节点的实测：

{table(values,['model','Mplus','Mminus','zero','negative_peak','negative_energy'])}

正负面积使用同一积分，不把理论零值填作数据。C1 与 Bernstein 的残差随
加密收敛至约 1e-8；Wendland 的中心是二次停滞，补偿幅度大得多。
Wendland 参数中的 R0 不起作用，不能将其解释为保留原核的半径。
原理想无限漂移数值截到 |x|=1e5，余尾上界约 1.0000000001e-5，
与官方无限 RDF 的中心补丁不同，不能默认为相同无补丁精确解。

有限笔画的普通 512² 高斯网格仍漏掉近轴细丝，C1 的积分残差约 -.64，
不能称为零矩验证通过。改用 y=±10t^4、分段 x 求积、256 节点和更小
RK4 .0125 后得到下表；同时保存所有加密层级与独立 DOP853 探针。
旧的 18 级自适应边界未完全解析尖细结构，新结果明确记录停止原因。

{table(finite,['model','finite_zero_x','positive','negative','adaptive_stop','adaptive_length','adaptive_area_error'])}

有限积分原量纲为 eps³，完整穿越的 M+/M- 原量纲为 eps²；表中都使用
归一化坐标，不能把两种积分的数值直接比较。

## 4. 求解器、局部误差与结构

扫描 RK4 .05/.1/.2/.4。E0 是精确 capsule 恒等判定；E1 解析跳过外部
进入前的时间；E2 用 22 次 bracket/refine 定位数值试步的退出事件。
E2 的内部流与事件仍是数值近似，不能称整条笔画精确。最大 50000 步，
超限/无法推进返回显式失败。近轴没有与路径长度无关的成本保证。
固定步隐式 midpoint 只作一轮有界对照，最多 16 次迭代、有失败计数，
不把有限迭代或状态依赖步长称为严格辛映射。

标准验证集结果（面积仅指可靠子集；reverse 是全部 528 点）：

{table(numerics,['kernel','E','P99','max','area_P99','trusted','reverse_P99','position_status'])}

完整门槛逐项判定如下；位置通过不能掩盖恢复误差或支撑失败：

{table(hardgates,['kernel','passed','reasons'])}

组合 Bernstein 验证集边界外最大归一化位移约 1.12e-19，实际量级很小，
但按严格零标准判失败；没有事后加入容差。它仍在开发集恢复非劣门槛失败，
所以即使单独解释边界舍入，也不能将其改写成整体通过。
选定 C1 的验证集 h 不变量 P99={fmt(selected_run['geometry']['invariant']['p99'])}，
semigroup P99={fmt(selected_run['geometry']['semigroup']['p99'])}。
固定步隐式 midpoint 的三档 quick 均未通过位置门槛，不据其局部面积值晋级：

{table(midpoint,['alpha','position_p99','status','fallback','seconds'])}

独立反例显示：即使高精度精确流的变分 det≈1，跨越尖点的粗有限差分
det 也可接近 0 或大于 6。v3 可信性由独立参考条件数、参考差分与变分
一致性、初始点与差分半径关系决定，再要求实际算法多尺度差分收敛。
连续 J 不代替实际离散 J；全部样本、排除样本、负 det 和条件数均保存。
这些数值证据不能证明全域单射，float32 量化也不可能给出实数域严格双射。

跨 mask 接缝的闭合边界，32768 点加密结果：

{table(mb,['method','relative_area_error','boundary_length'])}

此补充几何实验保持原先核心混合长度门槛不变。mask 的 Jacobian 包含
I+m J_d+d grad(m)^T，已与独立有限差分核对，未丢弃 mask 梯度项。

## 5. GPU 成本与应用性能

同 EGL context、预编译 shader、持久 buffer、5 次预热、15 次随机交替，
每次消费输出，测 65536/262144/1048576 样本。下表是 262144 样本：

{table(speed,['workload','C1_naive_ms','C1_E2_ms','C1_speedup','robust_speedup'])}

六类负载的 C1 与 robust E2 均未达到 1.5x，且全都更慢。
这些实测否定本实现的 E2 加速假设；不再扩展同类参数扫描。
22 次退出 bracket/refine 的额外运算是实现中的明确成本，但没有硬件计数，
不能将全部退化归因于某一 GPU 微架构因素。E0/E1 的独立数据也保留。
还测了 512²/1080p、1/4/16 spp 的持久帧循环（含回读）和冷启动离线
pipeline（含 context、编译、编码/磁盘）。完整 median/p10/p90 和原始计时
见 performance.json。跨模型的同任务成本与同模型加速分开。
1080p/16 spp 单笔画持久帧时间，官方 mask 约 26.25 ms，原 Body RK4 .1
约 30.00 ms，C1 E2 约 77.03 ms，Bernstein robust E2 约 86.84 ms；
这些跨模型数据没有显示应用级提速。
共享服务器负载未受本项目控制；occupancy、寄存器、硬件分支发散未测。
部分独立参考裁剪远超建议的 quick/standard 时长，已记录实际耗时和
4/16/32 进程调度；最多 48 个参考进程使用 144 逻辑核中的一部分。
没有把离线参考/编译成本计作 GPU device 提速，也没有减少参考采样来制造结果。

## 6. 长序列、颜色质量与图像

六类路径、三组独立种子，20/100/500/1000 次操作，4096 点。
独立参考按成本使用 4096/1000/100 点，明确超过首轮 32 点；不是全图
每点都求独立参考。1000 次后的 P99 恢复误差（三个种子的中位数，世界单位）：

{table(seqsummary,['family','official_mask','original_unmasked','quintic','best','best_robust'])}

短/稀疏路径的优势不意味着长期任意复合可靠。密集、交叉、重复近轴
可能强烈放大舍入和求解误差；精度消融也不能恢复每笔画后丢失的世界坐标位。
相应独立参考位置差与多尺度序列 Jacobian 见 sequences.json、
precision_sequences.json、sequence_geometry.json。

固定 padded domain [-5,5]² 中三种封闭颜料区域，1000 次 cluster、
1024²×16 spp 的最大相对质量误差：

{table(sample,['method','mass_max_relative_error'])}

同时保留 256²/4、512²/4、512²/16 的采样收敛结果。若高频细丝仍未
采样收敛，质量误差不能全归因求解器，也不能用低 spp 声称守恒。
原 single/cross/nonpareil/birdwing/random20/random100/zoom 场景保留，
提供 512² 4/16 spp、典型 1080p/16 和高倍裁剪。
Birdwing 只替换有限 rdSegment；rdLine1DS 与周期梳理语义保持原样。
同模型独立参考裁剪使用 16² 像素、64/256/1024 spp，每个样本 DOP853；
高 spp 不等于高空间分辨率，其他全图不是逐样本独立真值。
PSNR、global SSIM 与补充的 11×11 Gaussian windowed SSIM 分开命名。
对原模型的图像差异是行为差异，不能写成新求解器误差。
实际 GPU Bernstein robust 对相同独立参考裁剪的结果如下；颜色恰好相同
使 PSNR 为无穷，坐标仍有非零误差，不能据此声称精确求解。

{table(imagecheck,['spp','n','PSNR','global_SSIM','position_p99','position_max'])}

补充的 windowed_ssim.json 保存全部可比全图与独立裁剪的窗口 SSIM；
首个子像素的坐标场用于行为差异图，不冒充所有 spp 的误差分布。

## 7. 一次新保留集

选择记录先写入 final_selection.json，随后才执行新 heldout；其 SHA
写入 final_assessment.json。新长度、方向、尺度与种子保持独立。
位置 P99={fmt(assessment['error']['p99'])}、max={fmt(assessment['error']['max'])}，
invalid={assessment['error']['invalid']}；状态 {assessment['position_status']}。
结构门槛={assessment['structural_gate_passed']}，运行/支撑门槛=
{assessment['operational_gate_passed']}，完整局部门槛=
{assessment['heldout_local_hard_gate_passed']}；收紧参考最大差异=
{fmt(assessment['reference_convergence']['max'])}。
失败分组如下：

{table(hr['violations'],['region','length','p99','max'])}

最坏输入为 `{hr['worst_input']}`，区域 `{hr['worst_region']}`。
锁定后仅做失败诊断：12 个最坏样本的默认/收紧参考最大差异为
{fmt(failurediag['reference_convergence']['max'])}，CPU float64 RK4 .025
与收紧参考的最大差异为 {fmt(failurediag['cpu64_check']['max'])}。
最坏点横向 body64 坐标约 -4.6566e-10，而一次 NumPy float32 坐标变换
将其舍入为零。这与旋转后的近轴消减机制一致；该探针不等同于逐指令 GPU
复刻，不能据此唯一分解所有误差。没有改候选或再次选择留出方案。
独立 h 样本的核心改善={assessment['design']['gain']*100:.3f}%，
bootstrap 95% 区间={[float(x*100) for x in assessment['design']['bootstrap_gain_95']]}%。
另外新种子测试 100/1000 次 sparse/cluster/reversal，每类 100 点独立参考。
这里测试的是规则选出的 C1 回退，所以该改善相对 C1 为零；
不把此前 Bernstein 的 10.65% 模型设计改善冒充最终算法通过留出验证。
所有失败保留，没有根据 heldout 重新选择算法或放宽阈值。

## 8. 相关工作、局限与下一步判断

Mixwell 已有尖核、流线不变量、插入/移除共轭和逐样本逆向复合；
Mathematical Marbling/Oseen 已有解析剪切、有限笔画与可逆映射；
CFR-DFK/DDFKs 已有紧支撑 Wendland 无散度核；Darwin/return-flow 文献
早已研究漂移与补偿。零矩、Hamiltonian/RK4/midpoint 都不能单独称创新。
详见 [文献核查](literature.md)，保留主文位置、日期、版本及访问失败。

Kelvinlets 全文链接失效、Lu 2012 出版全文未取得，不能据此排除相关先例。
CFR-DFK 固定查询 SHA dcbf1923f22fabc087a79d9dc0402e384a97689e，未发现许可证，
没有引入其代码。官方 Mixwell SHA/许可及源码保持首轮原样。

有希望继续检验的是“同一有限支撑下补偿分布可控的笔刷设计 + 稳定逐点
求值”的组合；当前改进有限，长期误差和性能代价必须并列。下一轮若继续，
应首先处理长序列条件数/精度与真正的局部结构保持映射，再判断是否有独立
图形学贡献；不能以普通截断或 RK4 宣称顶会新方法。当前交付含负结果，
不承诺实时更快、任意序列守恒或原论文全部图像精确复刻。

## 图与复现

![Kernel design](../outputs/figures/kernel_design.png)
![Conservation](../outputs/figures/conservation.png)
![Performance](../outputs/figures/performance.png)
![Long compositions](../outputs/figures/composition.png)
![Finite-only scene gallery](../outputs/figures/gallery.png)
![Measured error, area and stretch](../outputs/figures/error_area_stretch.png)
![Adaptive boundaries](../outputs/figures/adaptive_boundaries.png)
![Behavior differences](../outputs/figures/behavior_difference_fields.png)

入口见 [round2 README](../README.md)。results.tsv、grouped_results.tsv 和
逐 run NPZ/JSON 记录原始证据，未测项为 NA。大型渲染场与参考缓存保留
在服务器，artifact_inventory.json 记录哈希。独立干净 worktree 的实测
复核结果见 clean_verification.json；若缺失该文件，不能声称该步骤已通过。
'''
    (ROOT/'docs/research_report.md').write_text(report,encoding='utf-8')
    limitations='''# 限制与未完成认证

- 连续流守恒与浮点离散守恒分开；中心经典 Jacobian、强拉伸和未收敛有限差分单列。
- 没有候选通过全部局部硬门槛；简单 C1 仅为诊断回退，不是完整验收成功。
- 新 heldout 近轴/停滞位置误差严重，P99 约 .578 eps、max 约 5.714 eps；不能泛化开发/验证的良好 pooled 位置结果。
- E2 在六类 262144 点负载均退化，1.5x 支撑加速挑战失败；应用级也未加速。
- 1000 次密集/近轴操作恢复误差仍可能显著；没有全域单射或无限序列保证。
- Cubic 高精度变分资格检查异常耗时，C02 结构结果 UNRESOLVED；其设计改善也未过门槛。
- Wendland 改变中心与混合幅度，不能用其不同图像作为求解器错误或新颖性证据。
- GPU 为共享 A6000；未测硬件 occupancy/寄存器/分支发散，未保证所有工作负载 1.5x。
- 全分辨率图像不是逐样本独立参考；独立裁剪仅 16² 空间像素，高 spp 不弥补空间分辨率。
- Kelvinlets、Lu 2012 全文核查不完整，Darwin 全文的本地下载受限；不宣称穷尽查新。
- 原 Figure/Demo 精确匹配继承 PARTIAL。Birdwing 的无限 RDF 保持原样，没有重定义完整周期核。
- 核搜索有限、原始无限漂移有 1e5 截断余尾界；不保证全局 Pareto 最优。
- 冻结门槛之后的测量修正保留旧清单/旧结果并重评；所有未测 ledger 字段为 NA。
'''
    (ROOT/'docs/limitations.md').write_text(limitations,encoding='utf-8')

def inventory():
    rows=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or any(x in p.parts for x in ['.repro_check','__pycache__','.pytest_cache','review']) or p.name=='artifact_inventory.json':continue
        if 'papers' in p.relative_to(ROOT).parts:continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        rows.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=h.hexdigest()))
    (ROOT/'experiments/artifact_inventory.json').write_text(json.dumps(rows,indent=2))

def main():
    _,seq=export();plots(seq);report(seq);inventory();print('Reports, ledgers, figures and artifact inventory generated',flush=True)

if __name__=='__main__':main()
