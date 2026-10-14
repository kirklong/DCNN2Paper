# Chromatic Transfer Functions + Auxiliary Driving Head

**Date**: 2026-03-18
**Status**: Implemented 2026-03-18
**Predecessor plans**: `plan_3_12_vsCode.md` (diagnosis), `auxiliary_head_plan.md` (architecture)

> **Critical update, 2026-04-21:** this document predates the discovery that
> per-band target normalization is a critical error. Statements below about
> independently normalizing each transfer-function column describe the historical
> implementation, not the desired CNN target. Future training targets must
> preserve u-band/reference-band amplitude ratios; only convolution kernels
> should remain per-band normalized.

## Motivation

The CNN training plateau has two compounding root causes:

1. **Half the training data is achromatic.** The exponential and gaussian TF shapes (50% of samples) use `repeat(Ψ_1d, 1, 6)` — all 6 Rubin bands get identical transfer functions. This teaches the network that wavelength-dependent features are unreliable, undermining the physical signal it needs to learn. The AD shapes (other 50%) *are* chromatic via Novikov-Thorne physics, but the mixed signal confuses early training.

2. **No driving lightcurve information.** The network performs blind deconvolution — recovering the TF without knowing the driving signal. The old working code provided the driving as an input channel, but the Rubin pipeline dropped it because it's unobservable in real LSST data. However, we can use it as a *training target* via an auxiliary head, getting the representation benefit without requiring it at inference.

## Approach

### Part 1: Chromatic Simple TFs

Scale all TF shape parameters with wavelength using the standard disk reprocessing relation:

    τ(λ) = τ_ref × (λ / λ_ref)^(4/3)

where `λ_ref = 3671 Å` (u-band). This gives a u-to-y ratio of ~3.7×, matching the physical expectation for accretion disk reprocessing.

`generate_simple_tf()` now selects one of two chromatic modes per sample (via `rand(rng)`):

- **80% — Noisy power-law**: `s_b = (λ_b/λ_ref)^(4/3) × exp(ε_b)` where `ε_b ~ N(0, 0.2²)`.  Clamped to [0.3, 6.0]. Prevents overfitting to the exact λ^(4/3) relation.
- **20% — Fully random**: `s_b ~ Uniform(0.3, 5.0)` independently per band. No wavelength ordering — y-band can be shorter than u-band. Teaches the network to handle non-standard chromatic structure without relying on wavelength ordering as a shortcut.

Applied to both exponential and gaussian shapes:
- **Exponential**: `τ_onset_b = τ_onset × s_b`, `τ_scale_b = τ_scale × s_b`
- **Gaussian**: `τ_center_b = τ_center × s_b`, `σ_b = σ × s_b`

**Historical implementation, now stale for CNN targets:** each column was
normalized independently so `sum(Ψ[:, b]) == 1`. Keep this only for convolution
kernels. The CNN target must use u-band/reference-band normalization.

After fixing `generate_simple_tf()`, regenerate the training dataset.

### Part 2: Auxiliary Driving Head

Add a second output head that reconstructs the driving lightcurve from the shared encoder features:

```
Input (nT, 12, B)
  → Shared Encoder (BatchNorm → Enc1 → Res1 → Attn → Enc2 → Res2)
  │
  ├─→ TF Decoder → (nT, 6, B)     Ψ(τ, λ)    [primary output]
  │
  └─→ Driving Decoder → (nT, 1, B)  Ĉ(t)      [auxiliary, training only]
```

**Training loss**: `L = L_TF + α(epoch) × L_driving`

where α decays from 1.0 to 0.1 over training. The driving head is a scaffold — it forces the encoder to learn a useful driving representation, but the TF decoder is the primary objective.

**At inference**: Only the TF decoder is used (`predict_tf(model, x)`). No driving input required.

**Key design decisions**:
- Fork after Residual Block 2 (encoder must build rich features before branching)
- Driving decoder is lightweight (2 Conv layers, ~2% of total params)
- No relu on driving output (driving is mean-subtracted, can be negative)
- Filter size caps applied: largeFilter ≤ 150 (was 730), mediumFilter2 ≤ 100 (was 365)

### Concurrent Fixes

- **Train/test split leakage**: Split by physical sample first, then expand augmentations (prevents same AGN system appearing in both sets)
- **Filter size caps**: Reduces largest Conv layer from 748K to 153K parameters

## Expected Outcome

- All training samples teach wavelength-dependent structure
- Encoder learns to internally represent the driving signal
- TF decoder benefits from the enriched encoder features
- Training should break through the plateau observed with the current architecture

## Files to Change

| File | What |
|------|------|
| `challenge/generate_test_data.jl` | Chromatic `generate_simple_tf()` |
| `challenge/generate_training_data.jl` | Same |
| `DCNN.jl` | `DualHeadCNN`, `CNN_dual_head`, `loss_dual_head`, `trainModel_dual!` |
| `load_rubin_data.jl` | Load driving, 3-tuple return, fix split |
| `train_rubin.jl` | Wire up dual-head training |
| `smoke_test_rubin.jl` | Update for dual-head |

## Experiment Plan

After implementation:

1. **Smoke test** (100 samples, 5 epochs) — verify shapes, loss decreases, both heads produce output
2. **Ablation on α_drv** — {0 (baseline), 0.1, 1.0, 5.0} initial driving weight
3. **Scale to 10k** with winning configuration, 100 epochs with autostop
4. **Compare** predicted TFs to ground truth, assess wavelength-dependent structure recovery
