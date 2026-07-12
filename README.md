# CPU-GPU Elasticity Reproducibility Artifact

This directory contains the reproducible simulation code for the revised
CPU-GPU elasticity manuscript.

## Run

```powershell
python .\elasticity_framework.py
```

The script writes all generated figures and the per-step metric trace to:

```text
..\paper\figs\
```

Main outputs:

- `baseline_metrics.csv`: per-step values of `xi`, `Gamma`, `Psi`, `CEI`, load variances, active fault counts, and injected fault rates.
- `figure_1_xi_over_time.png`
- `figure_2_Gamma_over_time.png`
- `figure_3_Psi_over_time.png`
- `figure_6_Gamma_comparison.png`
- `figure_8_CEI_vs_criticality.png`
- `4.png` and `5.png` for CPU/GPU load variance.

If `matplotlib` is unavailable, the script still writes
`baseline_metrics.csv` and regenerates dependency-free PNG figures with a
minimal built-in renderer. Install `matplotlib` and rerun the script for
publication-quality styling.

## Model Corrections Implemented

- `xi` is computed from normalized CPU-side and GPU-side log-elasticity proxies and is bounded by `(m+n)/(2*sqrt(m*n))`.
- `Gamma` uses `lambda_overhead` only as a redistribution-overhead penalty.
- `gamma` controls workload relaxation in the state update and is not used as the overhead penalty.
- `Psi` is computed over the active failed-resource set and is normalized by total equivalent capacity, not the workload matrix size `m*n`.
- CPU/GPU ratios are interpreted as equivalent-capacity bin ratios, not raw hardware counts.
- Failed resources remain active until their recovery deadlines, so recovery occurs over multiple steps.

## Empirical Benchmark Pipeline

Real SHOC/Rodinia results require locally built benchmark binaries. Once they
exist, edit `benchmark_config_template.json` so each command points to the
actual executable and run:

```powershell
python .\benchmark_runner.py --config .\benchmark_config_template.json --out ..\paper\figs\empirical_raw.csv --repeats 5
python .\empirical_analysis.py --input ..\paper\figs\empirical_raw.csv --out ..\paper\figs\empirical_summary.csv
```

The second command computes `xi_emp`, MAE/MAPE for `xi_pred` vs. `xi_emp`, and
the calibrated redistribution-overhead coefficient `lambda_calibrated`.

The current workspace environment check is recorded in
`benchmark_environment_report.md`.
