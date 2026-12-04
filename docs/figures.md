# Round 1 result figures

These plots summarize the measured evidence in [research_report.md](research_report.md).
CPU and GPU timing scopes are separate; kernel speedups do not imply the same pipeline speedup.

## Accuracy and execution cost

![CPU quick and GPU standard measurements](../outputs/figures/round1_pareto.png)

## Kernel and complete offline rendering

![GPU workloads and complete offline rendering](../outputs/figures/round1_performance.png)

## Independent reference and structure diagnostics

![Independent reference crop errors and fixed reliable geometry subset](../outputs/figures/round1_accuracy_structure.png)

## Deterministic reconstructed scenes

These are official-library reconstructions at identical 512 x 512 / 4 spp,
not official published-figure captures. Differences from B0 are not themselves errors against ground truth.

![Baseline and candidate reconstructions](../outputs/figures/round1_gallery.png)
