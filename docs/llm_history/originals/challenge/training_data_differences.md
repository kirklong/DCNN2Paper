# Training Set vs. Rubin Sample Data — Statistical Comparison

**Date:** 2026-04-15
**Training file:** `toy_data_mixed_ad50_gauss25_exp25_rubinparquet_28k_trueadredshift_mixeddriving_blr_latent24_v1.jld2`
**Sample data:** `challenge/data/DDF/DDF_10year/` (4,561 objects), `challenge/data/WFD/WFD_10year/` (4,615 objects)
**Comparison script:** `challenge/compare_training_vs_samples.jl` (2,000 training samples drawn with seed 42)
**Output files:** `training_vs_samples_per_band.png`, `training_vs_samples_colors.png`, `training_vs_samples_stats.csv`, `training_vs_samples_ks.csv`

## Summary

The training set deviates from both DDF_10year and WFD_10year in every tested per-band/per-lightcurve metric at KS p ≪ 0.01. Five distinct mismatches are described below, ranked by likely impact on CNN generalization.

**Critical update, 2026-04-21:** there is now a higher-priority TF target issue
than the lightcurve-distribution mismatches below. The loader-side scaling has
been fixed, but the local 50k WFD/DDF datasets sampled on 2026-04-21 are stored
with every `Ψ_AD` band integrating to 1. This erases u-band/reference-band
amplitude ratios in the training target. Regenerate/retrain before treating
model-quality differences as cadence/color/architecture effects.

## Median values per (band, metric, dataset)

| band | metric        | training | DDF_10yr | WFD_10yr |
|------|---------------|---------:|---------:|---------:|
| u    | n_obs         |    53    |   116    |    48    |
| u    | med_gap [d]   |    22.9  |    22.0  |    26.0  |
| u    | mean_mag      |    18.09 |    20.10 |    20.23 |
| u    | std_mag       |     0.116|     0.087|     0.108|
| u    | med_err       |     0.0071|    0.0071|    0.0153|
| g    | n_obs         |    66    |   272    |    57    |
| g    | med_gap [d]   |    14.0  |     7.0  |    19.5  |
| g    | mean_mag      |    18.17 |    20.02 |    20.06 |
| g    | std_mag       |     0.116|     0.081|     0.086|
| g    | med_err       |     0.0056|    0.0054|    0.0073|
| r    | n_obs         |   172    |   268    |   146    |
| r    | med_gap [d]   |     4.9  |     7.0  |     7.0  |
| r    | mean_mag      |    18.23 |    19.71 |    19.78 |
| r    | std_mag       |     0.117|     0.074|     0.085|
| r    | med_err       |     0.0055|    0.0052|    0.0076|
| i    | n_obs         |   174    |   269    |   148    |
| i    | med_gap [d]   |     6.0  |     7.0  |     8.0  |
| i    | mean_mag      |    18.29 |    19.33 |    19.63 |
| i    | std_mag       |     0.116|     0.067|     0.086|
| i    | med_err       |     0.0060|    0.0052|    0.0088|
| z    | n_obs         |   156    |   269    |   133    |
| z    | med_gap [d]   |     6.0  |     7.0  |     9.0  |
| z    | mean_mag      |    18.33 |    19.00 |    19.45 |
| z    | std_mag       |     0.117|     0.066|     0.088|
| z    | med_err       |     0.0058|    0.0052|    0.0107|
| y    | n_obs         |   154    |   172    |    87    |
| y    | med_gap [d]   |     1.04 |    10.0  |    20.0  |
| y    | mean_mag      |    18.37 |    18.19 |    18.84 |
| y    | std_mag       |     0.118|     0.062|     0.086|
| y    | med_err       |     0.0087|    0.0054|    0.0115|

## Findings (ranked by impact)

### 1. Mean magnitudes are ~1.5–2 mag too bright (systematic)

Training medians sit at ~18.1 in every band. DDF medians are 18.2–20.1; WFD medians are 18.8–20.2. This is a direct input to the CNN via the color channels `(mag − 22) / 3` built in `load_rubin_data.jl`, so the network will learn a feature range it will never see at inference time.

**Suspected cause:** the training sampler draws AGN luminosities/redshifts that concentrate too many bright sources, or the observed-frame magnitude calculation is missing a distance/K-correction term.

### 2. Training SEDs are essentially flat; real AGN have ~2 mag of color

Training `mean_mag` across u→y spans only ~0.28 mag (18.09→18.37). Real AGN span ~1.7–1.9 mag (u→y). The colors plot shows the g−r and r−i distributions for DDF/WFD extending to ~0.8, while the training distribution is a narrow spike near 0.

This is likely the single biggest signal the CNN will latch onto that does not generalize: the chromatic TF decoder relies on reading per-band color offsets, and if training color contrast is near zero, whatever the CNN learns about band-to-band variation is poorly constrained.

**Suspected cause:** the per-band mean magnitudes stored in `rubin_mean_mags` are being set to approximately equal values during generation (no per-band SED shape applied), even though the chromatic TF itself does apply λ^(4/3) scaling.

### 3. Variability amplitude is ~50% too large in training

Median per-lightcurve `std(mag)` is ~0.12 in every band for training, vs. ~0.07 (DDF) and ~0.09 (WFD). The CNN will learn to expect more signal than it will receive.

**Suspected cause:** driving-lightcurve DRW σ or the AD transfer function normalization is tuned hotter than Rubin-realistic values.

### 4. Cadence is roughly WFD-like in u/g and intermediate in r/i/z

Observation counts per 10-year lightcurve:

- u: training 53 ≈ WFD 48, << DDF 116
- g: training 66 ≈ WFD 57, << DDF 272
- r: training 172 between DDF 268 and WFD 146
- i: training 174 between DDF 269 and WFD 148
- z: training 156 between DDF 269 and WFD 133
- y: training 154 between DDF 172 and WFD 87

Not catastrophic — the training cadence is inside the DDF–WFD envelope for most bands — but the CNN will never see a DDF-dense u/g lightcurve during training. If the challenge objects include DDF fields, expect slightly degraded performance there from the extra (unseen) data density.

### 5. y-band median gap is 1.04 days — anomalous

Training y-band has a median inter-observation gap of ~1 day, compared with 10 days (DDF) and 20 days (WFD). y-band is normally among the sparsest Rubin filters, so a 1-day median is a strong indicator of a generator bug (e.g., y-band observations are being duplicated or interpolated onto a regular daily grid before saving).

### 6. Photometric errors match DDF but are ~2× too small vs. WFD

Training `med_err` tracks DDF to within ~10% in every band. Relative to WFD, training errors are 20–40% smaller (notable in u: 0.0071 vs 0.0153; i: 0.0060 vs 0.0088; z: 0.0058 vs 0.0107). Consistent with a generator that was tuned against DDF noise but not WFD noise.

## Recommended follow-ups

0. **Fix TF target normalization first** — save/load u-band/reference-band-normalized CNN targets while keeping per-band-normalized kernels for convolution. Existing model-quality conclusions are confounded until this is fixed and the models are retrained.
1. **Check the y-band cadence generator** — the 1-day median gap is almost certainly a bug.
2. **Verify `rubin_mean_mags` spans a realistic color range per sample** — if it is roughly flat, add an SED-based offset or sample per-band means from the actual DDF/WFD mean-mag distribution.
3. **Audit the mean magnitude sampling** — either rescale to hit the DDF/WFD median (~20) or draw luminosity/redshift pairs that reproduce the observed brightness distribution.
4. **Re-tune DRW σ / transfer-function amplitude** so that per-band `std(mag)` lands near 0.07–0.09.
5. **If WFD is in scope at inference time**, inflate training photometric errors to cover the WFD noise regime, or include WFD-cadence samples during generation.

## KS test flags (all p < 0.01 in all cells)

All 30 metrics (6 bands × 5 scalars) flagged as significantly different from both DDF and WFD. The largest KS D values are in `n_obs` for the well-sampled bands (D > 0.8 in u, g, r, i, z vs DDF), meaning the cadence distributions essentially do not overlap. Full KS table in `training_vs_samples_ks.csv`.
