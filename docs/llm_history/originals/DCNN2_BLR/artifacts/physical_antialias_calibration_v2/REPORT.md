# BLR physical-map anti-alias calibration

- Matched current/doubled-resolution maps: 80
- Sampling wall time: 86.12 s
- Current cloud particles: 100,000 short / 250,000 long
- Reference cloud particles: 200,000 short / 500,000 long
- Current DiskWind grid: 256 x 512
- Reference DiskWind grid: 512 x 1024
- Distortion guard: image NMSE <= 0.01, lag W1 <= 0.10 d, velocity W1 <= 50 km/s

## Universal-kernel result

- Velocity neighbor mixing: 0.0
- Lag neighbor mixing: 0.0
- Baseline median current/reference image NMSE: 0.002588
- Selected median current/reference image NMSE: 0.002588
- Fidelity improvement: 0.0%
- Median high-resolution distortion NMSE: 0.0
- Median marginal distortion: 0.0 d / 0.0 km/s

The universal optimum is zero because DiskWind/short is already much more converged than the other strata. Production therefore uses the independently guarded family/tier optima below.

## Selected family/tier kernels

| family | tier | velocity mix | lag mix | baseline NMSE | selected NMSE | improved maps | median change |
|---|---|---:|---:|---:|---:|---:|---:|
| diskwind | short | 0.0000 | 0.0000 | 0.000228 | 0.000228 | 0/20 | +0.00% |
| diskwind | long | 0.0000 | 0.1250 | 0.002556 | 0.001702 | 19/20 | -37.98% |
| cloud | short | 0.0625 | 0.0000 | 0.003006 | 0.002524 | 17/20 | -18.48% |
| cloud | long | 0.0625 | 0.1250 | 0.009000 | 0.005928 | 20/20 | -36.48% |

Representative long-tier before/after maps, signed residuals, and overlaid lag/velocity collapses are saved in `physical_antialias_examples.png`.

Full candidate metrics are saved in `candidate_summary.csv`; per-map measurements are in `per_map_metrics.csv`.
