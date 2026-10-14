# BLR Mean-Collapse Baseline Diagnostic

This report diagnoses the saved T09 epoch-20 checkpoint on the 288-row validation split.
No held-out test rows were read.

## Diversity metrics

| metric | prediction | target |
|---|---:|---:|
| Per-bin population variance | 5.578e-5 | 6.430e-4 |
| Modes containing 90% of variance | 4 | 17 |
| Leading-mode variance fraction | 0.594 | 0.223 |

- Prediction/target variance ratio: 0.0867.
- Normalized centered-contrast MSE: 1.0137. A value near one means predicted deviations
  from the population mean carry almost no correct sample-specific information.
- Validation W1: 17.2708 d versus 31.3957 d for the mean-target baseline.
- Velocity-centroid correlation: 0.7632.

## Objective-scale diagnosis

| weighted contribution | value |
|---|---:|
| Per-channel lag moments | 136.3567 |
| Velocity-integrated lag moments | 48.6542 |
| Mass-weighted W1 | 3.4542 |
| Negative-lag leakage | 0.0932 |
| Log-tail term | 0.0213 |
| Support-weighted plus channel-weighted MSE | 0.0034 |
| All lag/velocity smoothness terms | 3.44e-5 |
| Total TF objective | 188.5830 |

The two squared-moment terms contribute about 98% of the objective. They are measured in
squared days, while the globally normalized map MSE is numerically tiny. This strongly
favors correct population-average centroids and widths over sample-specific map diversity,
matching the observed combination of good centroid correlation and low variance.

## Repair ablations

1. Make the existing moment contribution configurable while retaining `moment_scale=1` as
   the exact compatibility default. Test `moment_scale=0.02`, which puts the combined
   moment and W1 contributions on comparable scales at the baseline checkpoint.
2. Add an optional normalized batch-centered contrast loss. It directly matches each
   sample's deviation from the batch mean rather than rewarding arbitrary variance.
3. Add a weaker optional variance-floor hinge targeting ratio 0.3. Never test or promote it
   alone; combine it with the correspondence-aware contrast term.
4. Separately test a local factorized-convolution 2D head because the rank-12 shared
   velocity basis retains only four effective prediction modes in this checkpoint.

All ablations use the fixed pilot cache, physical split, seed, batch sequence, and 20-epoch
budget recorded in `CURRENT_PLAN_AND_PROGRESS.md`.
