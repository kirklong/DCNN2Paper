# Toy Data Capability Plan

**Date:** 2026-04-15  
**Context:** follow-up to [training_data_differences.md](training_data_differences.md)

> **Critical update, 2026-04-21:** the statement below that the remaining
> important mismatches are not in the TF targets is stale. The loader-side
> scaling has been fixed, but the current generated/stored datasets still use
> per-band-area-normalized targets, erasing u-band/reference-band amplitude
> ratios. Finish
> `../RUBIN_CRITICAL_NORMALIZATION_FIX.md` before relying on this plan for
> another large training run.

## Goal

Bring the Rubin-toy generator to the point where it can produce training sets
that realistically target either the `WFD` or `DDF` challenge regimes without
changing the latent transfer-function physics pipeline.

**Stale as written:** the remaining important mismatches are not only in the
observed lightcurve layer. The critical TF target-normalization fix must come
first, then the lightcurve-layer mismatches below still need attention:

1. cadence regime (`WFD` vs `DDF`)
2. overall brightness distribution
3. per-sample color / SED distribution
4. variability amplitude
5. photometric error distribution

## Key conclusion

The current `lsst_cadence.parquet` is usable as a `WFD`-like backend, but it
cannot serve as the `DDF` backend:

- it does not reproduce the dense `u/g` visit counts seen in the DDF samples
- its `y`-band cadence is structurally wrong for both DDF and WFD comparison

So the cadence split needs to be:

- `WFD` → existing parquet backend
- `DDF` → new cadence parquet derived from the shipped DDF sample lightcurves

## Implemented groundwork

These pieces are now in place:

- `generate_toy_data.jl` has a `--cadence_profile {wfd,ddf,parquet}` flag
- `run_toy_rubin_parquet_28k_trueadredshift_mixeddriving_blr.sh` passes `CADENCE_PROFILE`
- `challenge/build_sample_cadence_parquet.py` builds a cadence parquet from a
  sample lightcurve directory by:
  - copying visit times per band
  - inverting the LSST noise model to recover `fiveSigmaDepth`
  - writing the schema expected by `lsst_pipeline.py`
- `challenge/fromWeixiang/lsst_cadence_ddf.parquet` has been generated from
  `challenge/data/DDF/DDF_10year`

Sanity check on that derived DDF parquet:

- `u`: `n_obs median = 116`, `med_gap = 22 d`
- `g`: `272`, `7 d`
- `r`: `268`, `7 d`
- `i`: `269`, `7 d`
- `z`: `269`, `7 d`
- `y`: `170`, `10 d`

Those line up with the DDF targets in
[training_data_differences.md](training_data_differences.md).

## Remaining work

### 1. Replace flat brightness/color sampling with empirical profile-conditioned sampling

**Problem**

The current Rubin toy path still chooses:

- a scalar `m0`
- fixed, nearly flat per-band offsets derived from wavelength only

That is why training lightcurves are too bright and almost colorless.

**Plan**

For `cadence_profile in {wfd, ddf}`:

- build an empirical catalog of per-object `rubin_mean_mags` from the matching
  sample directory
- sample one real mean-mag vector per synthetic object
- add the synthetic fluctuations on top of that vector directly

**Expected effect**

- correct overall brightness distribution
- correct color spread across `u→y`
- removes the current “flat SED” failure mode

**Code changes**

- add a sample-mean-mag loader/cache in `lsst_pipeline.py` or a small Julia-side helper
- replace `sample_source_brightness_at_cadence(...)` in profile mode with:
  - `sample_profile_mean_mags(profile)`
- store the sampled vector as `rubin_mean_mags`

### 2. Calibrate variability amplitude after convolution

**Problem**

Current training lightcurves have `std(mag)` that is too large by roughly
`30–50%` relative to both WFD and DDF.

**Plan**

Introduce a profile-dependent variability calibration step after convolution and
before Rubin sampling:

- compute a scalar amplitude factor `a`
- apply `reprocessed .= a .* reprocessed`
- tune `a` to match the target per-band `std(mag)` distribution

Two acceptable implementations:

- one global factor per profile (`a_wfd`, `a_ddf`) for the first pass
- later, draw `a` from a narrow profile-specific distribution if needed

**Expected effect**

- shifts training `std(mag)` down into the observed DDF/WFD regime
- reduces the current brightness-window failures in DDF mode

**Code changes**

- add `--variability_scale` or profile-specific defaults in `generate_toy_data.jl`
- calibrate against `compare_training_vs_samples.jl`

### 3. Use profile-specific photometric error targets

**Problem**

The current WFD-vs-DDF error behavior is not matched cleanly:

- existing parquet noise resembles DDF more than WFD
- DDF derived parquet now has visit timing and inferred depth, but its final
  error behavior still needs validation after the brightness fix

**Plan**

After fixing `rubin_mean_mags`, compare synthetic `med_err` again.

If still mismatched:

- apply a profile-specific correction to `fiveSigmaDepth`
- or a multiplicative correction to the final error draw

This should be a second-order correction, not the first fix.

### 4. Keep cadence as a backend choice, not a global constant

**Problem**

We will train WFD and DDF separately, so cadence choice must be explicit and
reproducible.

**Plan**

Use:

- `CADENCE_PROFILE=wfd` → existing `lsst_cadence.parquet`
- `CADENCE_PROFILE=ddf` → derived `lsst_cadence_ddf.parquet`

Keep `parquet` as a compatibility alias for `wfd`.

**Reason**

This keeps the current Python pipeline intact and avoids introducing a second
sampling codepath unless the stats force it later.

### 5. Add a validation gate before long training runs

**Problem**

We have repeatedly found generator issues only after expensive training.

**Plan**

Before launching any long run:

1. generate a `1k–2k` smoke dataset
2. run `compare_training_vs_samples.jl`
3. require the following before full training:
   - per-band `n_obs` medians within tolerance of target profile
   - per-band `med_gap` medians within tolerance
   - mean-mag color span roughly matched
   - `std(mag)` within target band

## Recommended implementation order

1. lock in cadence backend split (`wfd` current parquet, `ddf` derived parquet)
2. switch mean-mag sampling to empirical per-profile vectors
3. tune variability amplitude
4. retest noise/error distributions
5. only then launch full training

## Why this order

Brightness/color is the biggest remaining mismatch visible to the model. It is
also currently entangled with the DDF brightness-window warnings. Fixing that
first makes the later error and amplitude calibration much more interpretable.
