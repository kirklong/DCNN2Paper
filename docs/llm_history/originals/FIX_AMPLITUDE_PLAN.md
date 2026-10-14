# Fixing Inter-Band Transfer-Function Amplitudes

## Problem and required data repair

The stored targets were already normalized with one u-band-derived scalar, so
their cross-band area ratios were correct. The synthetic light-curve forward
model nevertheless normalized every band to unit area before convolution. It
then multiplied each full band flux by a constant SED factor and subtracted the
band's mean magnitude. Both the TF area and SED factor therefore became constant
magnitude offsets and cancelled exactly. The model saw shape and delay
information but not the target amplitude ratios.

The repaired forward model treats a transfer function as a linear responsivity
around a steady source state:

```text
D(t)       = Dbar * (1 + delta_d(t))
delta_F_b  = kappa * convolution(Psi_b, delta_d)
F_b(t)     = 1 + delta_F_b(t)
```

Here `delta_d` is obtained by converting driving magnitudes to flux, dividing
by mean flux, and subtracting one. `Psi_b` is the amplitude-bearing,
u-reference-normalized response. Its area now changes the fractional variable
component relative to the fixed baseline and cannot cancel during magnitude
centering. Empirical mean magnitudes provide the steady SED and brightness.

The shared implementation is in `forward_response.jl`. All dataset generators
must call it rather than creating their own normalization or SED-scaled
convolution path.

### Forward-model contract

- Preserve each response column's original discrete sum when interpolating to
  the driving cadence. Never normalize individual bands.
- Use a single sample-level response efficiency for all bands:
  `log10(kappa) ~ Normal(0, 0.3)`, clipped to `[0.25, 4]`.
- Enforce a minimum relative flux of `0.05` by lowering that one shared `kappa`.
  Never clip bands independently.
- Use `Psi_AD` as the forward response for pure samples and the amplitude-bearing
  `Psi_contaminated` as the forward response for BLR samples. `BLR_contaminate`
  returns unit-area shape mixtures; reconstruct their total areas before forward
  generation. The grading target remains pure `Psi_AD` in both cases so the
  network learns to ignore the BLR nuisance.
- Store `response_kappa_drawn`, `response_kappa_positive`,
  `response_kappa_final`, `response_positivity_limited`, and
  `response_min_flux` for every sample.
- Store `forward_response_model = "additive_fractional_flux_v1"`, the kappa
  prior, flux floor, target convention, and `default_target_tf = "pure"`
  in dataset metadata.
- Rubin brightness-feasibility backoff must lower `kappa`, rerender the exact
  response, and resample the cadence. It must not rescale the latent driver or
  already-rendered magnitude curves.
- Crossed pools store `Psi_response`, not `Psi_for_conv`, and consumers reject
  pools without the new forward-model metadata.

Existing pre-fix WFD/DDF variability scales were calibrated with the
erased-amplitude forward model and are stale.

**Superseded 2026-07-24.** A production-style 100-sample smoke test originally
selected `0.35`, reporting six-band median sigma-excess at 0.76--1.22x the
targets. That did not survive a larger check: the 50k DDF dataset generated at
`0.35` measures 0.63--0.91x the targets on the 10-year baseline, because a
100/200-sample run draws an unrepresentative AD pool and a low kappa median
(0.888 vs 1.0), biasing sigma-excess ~12% low. Two corrections followed.

1. `amp_beta_min/max` moved from `[-0.4, 4/3]` (mean +0.467) to
   `[-1.13, 0.61]` (mean -0.26). The old upper edge reused the lambda^(4/3)
   *delay* exponent as an *amplitude* exponent, which made the toy half of the
   dataset get more variable toward the red (y/u 1.65) while both the AD physics
   (0.89) and the data-challenge sample (0.83) get less variable. Measured
   mixture tilt after the change: 0.81 (DDF), 0.80 (WFD).
2. `PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES` recalibrated against
   `PROFILE_SIGMA_EXCESS_TARGETS` on merged multi-shard 10-year smoke sets:
   **DDF 0.53, WFD 0.51**. Worst-band deviation 8.5% (DDF, n=800) and 3.8%
   (WFD, n=600); positivity limiter <= 0.5%, brightness backoff 0%.

The scale must be calibrated *after* any change to the beta prior, since the
prior sets the band areas that drive sigma-excess. Leave `VARIABILITY_SCALE`
unset to use the per-profile default; an explicit numeric override remains
available. Calibration tooling: `calibrate_variability_scale.jl`,
`diagnostic_snr_compare.jl`.

## Ranked architecture options after the data baseline

Do not implement an amplitude-specific head until a normal baseline has been
trained on an `ampfix_v1` dataset. The old data contained no direct amplitude
signal, so architecture comparisons on it are not meaningful.

### 1. Frozen residual cross-band gain head

This is the cheapest and safest first architecture experiment. Preserve a
trained baseline's predicted TF shapes and learn only a six-band multiplicative
correction.

Implementation:

1. Load a converged `unet_attn_prog_tuned_ms` checkpoint trained on amplitude-
   fixed data and freeze every existing parameter.
2. Take the shared bottleneck/global pooled representation immediately before
   the final TF decoder. If that tensor is inconvenient, pool the last shared
   decoder feature map over time.
3. Add a small MLP: pooled features -> hidden width 16 or 32 -> six log gains.
   Initialize its final weights and biases to zero, making every initial gain 1.
4. Remove the unidentifiable global scale by subtracting the u-band log gain:
   `relative_log_gain = raw_log_gain - raw_log_gain[1]`.
5. Bound corrections with `gain = exp(0.7 * tanh(relative_log_gain))`, then
   multiply each baseline output band by its gain. This permits useful changes
   while preventing extreme corrections during the short fitting stage.
6. Train only the new head. Use the ordinary unnormalized TF reconstruction
   loss; shape-only W1/moment terms can remain for reporting but provide no
   gradient advantage to a pure gain head.
7. Compare area-ratio correlation/MAE and verify that per-band normalized shape
   W1 and centroid error do not regress.

Pros:

- Minimal code and compute; reuses a working shape/delay solution.
- Near-zero risk of damaging learned shapes.
- Direct diagnostic of whether shared features already contain amplitude
  information.

Cons:

- Cannot repair amplitude information discarded by the existing bottleneck.
- A frozen base may encode amplitude-dependent shape errors the head cannot undo.
- It is a two-stage model and checkpoint workflow.

Acceptance: cross-band area-ratio MAE improves materially over the amplitude-
fixed baseline with no meaningful normalized-shape or centroid regression.

### 2. Integrated shape-times-gain output factorization

This is the preferred native architecture if option 1 establishes that gains
are learnable. Make the output parameterization explicitly separate temporal
shape from band area.

Implementation:

1. Keep the current shared encoder/decoder as a shape-logit producer with six
   output channels.
2. Convert each band's nonnegative logits to a unit-area shape using softplus
   followed by division by its time-axis sum plus a small epsilon.
3. Add a global pooled gain head from shared features that emits six positive
   band areas. Anchor its u-band area to the dataset/model output scale and
   represent the other five as relative log gains.
4. Form the final TF as `shape[:, b] * area[b]`.
5. For u-band anchoring, either set u area exactly to `y_scale` or predict one
   global positive scale and five relative gains. Use the exact convention that
   matches the loader's single u-derived target scaling; do not normalize the
   final six columns independently.
6. Expose both `shape` and `area` in the model return during training so
   diagnostics can distinguish timing errors from gain errors. Preserve the
   existing plain TF return for inference callers.
7. Initialize the gain head near the training-set median log-area ratios.
   Zero initialization is acceptable when targets are centered around unity.

Pros:

- Makes area ratios an explicit identifiable prediction problem.
- Shape losses act only on shape; amplitude losses act on meaningful gains.
- Easy to inspect and calibrate.

Cons:

- Requires retraining rather than checkpoint-only correction.
- The normalization operation couples all time bins within each band.
- Care is needed around nearly empty shapes and output-grid truncation.

Acceptance: predicted area-ratio dispersion and correlations approach the true
distribution while normalized-shape W1 and centroid metrics remain at least as
good as the ordinary amplitude-fixed baseline.

### 3. Shared gain prediction across multiscale decoder outputs

Use this only if the multiscale auxiliary heads remain important during
training. A single gain vector should control every resolution rather than
allowing each auxiliary output to invent a different amplitude solution.

Implementation:

1. Build the gain head once from the deepest shared representation.
2. Make every full/coarse TF head emit unit-area shapes.
3. Apply the same six-band area vector to every scale after resampling shapes to
   that scale.
4. When constructing coarse targets, preserve target areas through resampling.
5. Report cross-scale gain consistency by construction and retain existing
   multiscale shape losses.

Pros:

- Prevents contradictory amplitude supervision at different resolutions.
- Adds very few parameters beyond option 2.
- Keeps the useful multiscale timing supervision.

Cons:

- More invasive than a single-output factorization.
- Incorrect coarse-target resampling can silently reintroduce normalization
  errors.
- Provides little benefit if auxiliary heads are weakly weighted or removed.

Acceptance: every scale reconstructs the same target areas within numerical
tolerance and full-resolution amplitude metrics improve without multiscale
training instability.

### 4. Wavelength-structured gains, then band-token attention if needed

Use cross-band structure as a regularizer when independent gain prediction is
too noisy. Begin with the cheap wavelength model; add attention only if residual
ratios contain demonstrably non-smooth structure.

Implementation, wavelength version:

1. Predict a low-order function of log wavelength, such as an intercept plus
   slope and curvature, from global shared features.
2. Evaluate it at the six fixed Rubin wavelengths and anchor it to u.
3. Optionally add six small zero-centered residuals with strong shrinkage.
4. Multiply the factorized unit-area shapes by these structured gains.

Implementation, token-attention version:

1. Create six learned band embeddings augmented with normalized log wavelength.
2. Cross-attend those tokens to pooled temporal/encoder features.
3. Emit one anchored log gain per token and use the same shape-times-gain output
   contract as option 2.
4. Keep the attention block small: one layer, one or two heads, and a modest
   embedding width. This is gain estimation, not a second temporal decoder.

Pros:

- Uses the physical ordering of the bands and shares statistical strength.
- Can reduce noisy or implausibly jagged gain estimates.
- Token attention can represent BLR-induced non-smooth wavelength dependence.

Cons:

- A low-order curve can underfit real BLR edges or object-specific structure.
- Attention is less interpretable and more expensive than the preceding options.
- Strong structure can bias predictions if the simulated wavelength prior is
  narrower than real data.

Acceptance: structured residual diagnostics show improvement over independent
gains, especially on held-out BLR samples, without compressing the true ratio
distribution.

## Validation and production sequence

1. Run `julia --project=. test_forward_response.jl`.
2. Generate a tiny local smoke dataset and verify its metadata, finite flux
   response, target areas, kappa fields, and loader compatibility. Do not create
   the full 10-year dataset locally.
3. On the supercomputer, generate small WFD and DDF pilots with data version
   `ampfix_v1` and the calibrated default variability scale `0.35`.

   ```bash
   TOTAL_SAMPLES=500 VARIABILITY_SCALE=0.35 DATA_VERSION=ampfix_v1 \
     bash run_generate_profile_datasets.sh WFD
   TOTAL_SAMPLES=500 VARIABILITY_SCALE=0.35 DATA_VERSION=ampfix_v1 \
     bash run_generate_profile_datasets.sh DDF
   ```
4. Check positivity-limiter frequency, brightness feasibility backoff,
   saturation/faint rejection, sigma-excess agreement, and area-versus-
   variability diagnostics. Override `0.35` only if the larger pilot warrants it.
5. Generate each full 10-year profile dataset with the calibrated explicit
   scale, then derive 3-year and 1-year datasets from the corresponding 10-year
   artifact. Regenerate DRW caches; never reuse pre-fix caches.

   ```bash
   TOTAL_SAMPLES=50000 VARIABILITY_SCALE=0.35 DATA_VERSION=ampfix_v1 \
     bash run_generate_profile_datasets.sh WFD
   TOTAL_SAMPLES=50000 VARIABILITY_SCALE=0.35 DATA_VERSION=ampfix_v1 \
     bash run_generate_profile_datasets.sh DDF
   ```
6. Train an unchanged architecture baseline with the pure target. BLR samples
   must still use the contaminated forward response, making BLR removal part of
   the inverse problem. Only then
   begin option 1 and proceed down the ranking if justified by diagnostics.

The production launcher defaults to `DATA_VERSION=ampfix_v1`, which prevents
accidental overwrite or reuse of the previous `va`/`v1` lineage.
