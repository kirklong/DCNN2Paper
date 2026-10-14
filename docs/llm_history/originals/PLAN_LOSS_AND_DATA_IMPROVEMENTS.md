# Plan: Loss-Term and Data-Generation Improvements (AD-Targeted)

**Written:** 2026-07-18, against commit `e87f6aa` ("Default --band_weight to per_sample").
**Companion plan:** `PLAN_GENERATIVE_FLOW_HEAD.md` (independent — neither plan blocks the
other, but Part 6 tooling here is reused by that plan's evaluation).

> **Note on line numbers.** Anchors below are `file:line` at commit `e87f6aa`. Lines will
> drift as parts are implemented — always locate code by the quoted function/variable name,
> and use the line number only as a starting hint.

---

## Part 0 — Background and hard constraints

### Why this plan exists

Per-subset analysis of the current best model (the "vb" run:
`alpineModels/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_10yr_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_vb_fullrange`,
trained with `--band_weight per_sample`, val W1 = **1.572 d**, train W1 = 1.36 d) showed:

| Finding | Numbers |
|---|---|
| AD family is worst | all-band W1: AD **1.90 d** vs gaussian 1.26 / exponential 1.23 |
| Gap is shape, not lag range | at *matched* true y-band delay 20–40 d: AD 4.39 d vs 2.1–2.3 d |
| Tail mass misallocated (AD, y band) | predicted mass fraction at τ∈[40,80) d = 0.146 vs true 0.099; at τ∈[80,200) d = 0.006 vs true 0.022 |
| Negative-lag leakage (AD, u band) | ~1.0% of predicted mass at τ<0 when truth has none (other families: 0.03%) — hedging against the ~10% of simple-family samples that do have negative lags |
| Amplitude ratios not learned | y/u band-sum ratio: corr(pred, true) ≈ 0.1; predicted spread collapsed to family mean (AD true 0.94±0.37 → pred 0.89±0.15) |
| Amplitude-ratio prior is bimodal by construction | simple families use λ^(4/3) area scaling → y/u ≈ 3.7, real AD pool → y/u ≈ 0.94; nothing in between |

This plan attacks these with three loss terms and one data-generation change, plus the
tooling and experiment protocol needed to prove (or disprove) each change on the AD subset.

### Hard constraints (do not violate)

1. **MSE + moment terms remain the dominant loss components.** The new terms are small
   correctives. Recommended weights below target ≤ 10% loss contribution each.
2. **Every new loss term defaults to `0` (off) and the `0` path must be bit-identical to
   current behavior.** Follow the precedent of `band_weight_mode = :none` in
   `tf_single_scale_loss` (DCNN.jl:1662): when the weight is zero, do not even compute
   the term.
3. **The project stays redshift-agnostic and physics-agnostic.** No redshift inputs, no
   physics-parameterized decoders. Reported TFs are observer-frame.
4. **Loss weights must derive from the true target `y` only, never from the prediction
   `ŷ`.** Same invariant documented above `per_sample_band_weights` (DCNN.jl:1648).
5. **All loss arithmetic in Float32** (GPU). CLI parsing follows the existing pattern
   `Float32(parse(Float64, ...))` (see `--support_weight`, train_rubin.jl:257).
6. **Never compare raw scheduled-loss values across runs with different weight settings.**
   Only the fixed W1 metric (`evaluate_tf_w1*`) is comparable. This is already project
   policy since the band-weight experiment (see memory/PROJECT_STATE).

### The loss-plumbing chain (memorize this — Parts 1–3 all thread through it)

```
train_rubin.jl CLI flags
  → trainModel_dual!(...) kwargs               (DCNN.jl:1299)   [dual-head path, default]
  → lossFunc closure                            (DCNN.jl:1316)
  → loss_dual_head_scheduled(...)               (DCNN.jl:1237)  [applies epoch decay]
  → loss_dual_head(...)                         (DCNN.jl:1209)
  → tf_prediction_loss(tf_out, y_tf; ...)       (DCNN.jl:1704)  [primary + 3 aux heads]
  → tf_single_scale_loss(...) per scale         (DCNN.jl:1662)

and, in parallel, for the --no_dual_head path:
train_rubin.jl → trainModel!(...)               (DCNN.jl:2123)
  → lossFunc closure                            (DCNN.jl:2136)
  → loss_weighted_smooth_scheduled(...)         (DCNN.jl:1810)
  → loss_weighted_smooth(...)                   (DCNN.jl:1786)
  → tf_prediction_loss(...)
```

Every existing per-term kwarg (e.g. `moment_mean_weight`) appears at **all** of these
levels plus: the CLI defaults block (train_rubin.jl:186–235), the flag-override block
(train_rubin.jl:239–296), the config `jldsave` (train_rubin.jl:384–428), the resume-restore
block (train_rubin.jl:325–364), the startup printout (train_rubin.jl:432+), and mirrored in
`smoke_test_rubin.jl`. New kwargs must appear in every one of those places. Use
`moment_mean_weight` as the template: grep it across `DCNN.jl`, `train_rubin.jl`,
`smoke_test_rubin.jl` and replicate each occurrence for the new kwarg.

---

## Part 1 — Differentiable W1 loss term (small weight)

### What

Add the 1-D Wasserstein distance — already implemented exactly as the eval metric
`tf_w1_sum` (DCNN.jl:1599) — as an optional training-loss term. W1 compares
mass-normalized CDFs, so it is purely shape/placement-sensitive: it directly penalizes
the AD tail-misallocation failure that MSE barely sees (tail values are tiny, so their
squared errors are tiny, but their *cumulative displacement* is large).

### How

1. In `DCNN.jl`, directly below `tf_w1_sum`, add:

   ```julia
   # Per-TF mean W1 in days — batch-size independent, suitable as a loss term.
   # tf_w1_sum is already Zygote-differentiable (cumsum, max, ./ all have rules).
   tf_w1_mean(ŷ, y; dt_out::Float32=1.0f0) =
       tf_w1_sum(ŷ, y; dt_out=dt_out) / (size(y, 2) * size(y, 3))
   ```

   Note `tf_w1_sum` already calls `primary_tf_output` and `truncate_tf_prediction`
   internally, so it can be handed the raw model output.

2. In `tf_prediction_loss` (DCNN.jl:1704): add kwarg `w1_weight::Float32=0.0f0`. After
   the aux-head loop, before `return L`:

   ```julia
   if w1_weight > 0
       L += w1_weight * tf_w1_mean(primary_tf_output(ŷ_pred), y; dt_out=Float32(dt_out))
   end
   ```

   **Apply to the primary output only — do NOT add this inside `tf_single_scale_loss`.**
   `tf_single_scale_loss` is called once for the primary output and once per multiscale
   aux head (3 of them for `unet_attn_prog_tuned_ms`); putting the term there would count
   it 4× at inconsistent resolutions.

3. Thread `w1_weight` through the chain in Part 0: `loss_weighted_smooth`,
   `loss_weighted_smooth_scheduled`, `loss_dual_head`, `loss_dual_head_scheduled`,
   `trainModel_dual!` (both the signature and the `lossFunc` closure at DCNN.jl:1316),
   `trainModel!` (signature and closure at DCNN.jl:2136). Pass as a constant — it is
   **not** decayed with `decay^epoch` (W1 is the target metric; annealing it away would
   be self-defeating).

4. `train_rubin.jl`: default `w1_weight = 0.0` in the defaults block; parse
   `--w1_weight` in the flag block (Float32 pattern); pass at **both** `trainModel!`
   (~line 640) and `trainModel_dual!` (~line 669) call sites; add
   `w1_weight = w1_weight` to the config `jldsave` (line 384); add a resume-restore line
   following the `haskey` pattern:
   `if "--w1_weight" ∉ explicit_flags && haskey(cfg, "w1_weight"); w1_weight = cfg["w1_weight"]; end`
   (missing key in old configs ⇒ stays 0, correct); add to the startup printout near the
   `moment weights:` line.

5. `smoke_test_rubin.jl`: mirror the flag (see how `--band_weight` is mirrored at
   smoke_test_rubin.jl:42–52 and passed at lines 206 and 240).

### Recommended value (and the scale math to re-derive it)

From the vb run: converged training loss ≈ 2,339 summed over 625 batches ⇒ per-batch mean
total loss ≈ **3.7**. Converged train W1 ≈ **1.4 d**. So `w1_weight = 0.2` contributes
≈ 0.28, i.e. **~7% of the total loss**. Start there; `0.5` (~19%) is the aggressive end.
Do not exceed ~0.5 without rerunning the contribution check below.

### Checks before proceeding

- **C1.1 — GPU gradient smoke.** Before any full training, run (adjust batch/dims down if
  no local GPU; the point is that Zygote can differentiate `cumsum` on the device used
  for training):

  ```julia
  # julia --project=. gradient_smoke.jl   (temporary script, delete after)
  using Flux, CUDA, Zygote
  include("DCNN.jl")
  ŷ = CUDA.functional() ? cu(rand(Float32, 460, 6, 4)) : rand(Float32, 460, 6, 4)
  y  = CUDA.functional() ? cu(rand(Float32, 460, 6, 4)) : rand(Float32, 460, 6, 4)
  g = gradient(p -> tf_w1_mean(p, y; dt_out=0.5f0), ŷ)[1]
  @assert !isnothing(g) && all(isfinite, Array(g))
  println("W1 gradient OK, mean |g| = ", sum(abs, Array(g)) / length(g))
  ```

- **C1.2 — Zero-weight bit-identity.** Run the smoke test twice
  (`julia --project=. smoke_test_rubin.jl challenge/test_rubin_100.jld2 --drw_cache smoke_drw_cache.h5`),
  once on the pre-change commit and once post-change with `w1_weight` left at default.
  Logged per-epoch losses must be identical (same seed ⇒ same numbers). If they differ,
  the guard `if w1_weight > 0` is missing somewhere.
- **C1.3 — Contribution fraction.** With `--w1_weight 0.2` on one batch (the smoke test
  prints initial losses; alternatively add a temporary `@show` of each term), confirm the
  W1 term is 3–15% of the total. Outside that range ⇒ recompute the scale math (dataset-
  dependent) before training.
- **C1.4 — Degenerate-input sanity.** `tf_w1_mean` must return a finite value when
  `ŷ` is all zeros (the `eps=1f-6` mass guard in `tf_w1_sum` handles this — verify once
  with an explicit all-zeros call).

### Known interactions / pitfalls

- `tf_w1_sum` normalizes per band, so this term carries **no amplitude information** —
  amplitude learning still flows exclusively through the MSE terms. That is intentional
  (constraint 1) and must be stated in any results writeup.
- Early in training, softplus outputs are near-uniform small values; the W1 term is
  well-behaved there (CDF of near-uniform vs true CDF), no warmup needed.

---

## Part 2 — Log-domain tail term (small weight)

### What

AD tails span ~2 decades of Ψ. Plain MSE is blind below ~1% of peak, which is why the vb
model predicts a quarter of the true mass at τ∈[80,200) d. A log-domain MSE weights
*relative* error, making the faint tail visible to the optimizer.

### How

1. In `DCNN.jl` (near `tf_w1_mean`):

   ```julia
   # Relative-error (log-domain) term: sensitive to the faint TF tail that plain MSE
   # ignores. ε sets the floor below which differences stop mattering.
   function tf_logtail_loss(ŷ, y; eps::Float32=1f-2)
       ŷp = max.(ŷ, 0f0)          # softplus head is ≥0 already; defensive
       return Flux.mse(log1p.(ŷp ./ eps), log1p.(y ./ eps))
   end
   ```

2. In `tf_prediction_loss`, next to the Part-1 addition, kwargs
   `logtail_weight::Float32=0.0f0`, `logtail_eps::Float32=1f-2`:

   ```julia
   if logtail_weight > 0
       ŷ_primary = truncate_tf_prediction(primary_tf_output(ŷ_pred), y)
       L += logtail_weight * tf_logtail_loss(ŷ_primary, y; eps=logtail_eps)
   end
   ```

   (If Part 1 is already in place, compute `ŷ_primary` once and share it between the W1
   and log-tail branches — but note `tf_w1_sum` does its own truncation; passing it the
   already-truncated array is fine and avoids doing it twice.)

3. Thread `logtail_weight` and `logtail_eps` through the identical chain as Part 1
   (all loss functions, both trainers, CLI flags `--logtail_weight` / `--logtail_eps`,
   config save + resume-restore with `haskey` guard, printout, smoke-test mirror).
   Constant, not decayed.

### Choosing ε and the weight (re-derivable reasoning)

Targets are u-band-scaled to `y_scale = 50` summed over ~65 support bins at 0.5 d
resolution ⇒ typical peak bin values 1–5, tail values 10⁻³–10⁻¹. `eps = 1e-2` puts the
sensitivity floor at the bottom of the real tail range: a bin where truth is 0.1 and
prediction is 0.01 contributes `(log1p(1) − log1p(10))² ≈ 2.9` — visible — while
noise-level differences below 0.01 are compressed. The term's raw magnitude is O(0.1–1)
per batch mean; with total per-batch loss ≈ 3.7, **start at `logtail_weight = 0.1`**
(a few % contribution) and verify with C2.2.

### Checks before proceeding

- **C2.1 — Zero-weight bit-identity** (same procedure as C1.2).
- **C2.2 — Contribution fraction** 2–10% at `logtail_weight = 0.1` on one batch.
- **C2.3 — Behavioral target.** After the Part-7 Run A retrain, the y-band mass fraction
  at τ∈[80,200) d on AD test samples (Part 6 tooling reports this) must move from
  vb's 0.006 toward the true 0.022. If it moves < 2× while W1 is flat, double
  `logtail_weight` once before concluding the term doesn't work.

### Pitfalls

- Do **not** apply this term to the aux heads (`resize_tf_target`'s linear upsampling
  distorts the log-domain values disproportionately).
- ε must be Float32 (`1f-2`); a Float64 literal will silently promote the whole
  broadcast on GPU.

---

## Part 3 — Negative-lag leakage penalty

### What

For samples whose true TF has no mass at τ<0 (all AD samples, ~90% of simple ones), the
vb model still predicts ~1% (AD) of its mass there — hedging against the minority of
negative-lag training samples. Penalize predicted negative-lag mass *only* when the truth
has essentially none there.

### How

1. In `DCNN.jl`:

   ```julia
   # Penalize predicted mass at τ<0 for (sample, band) pairs whose true TF has none.
   # The gate derives from y only (never ŷ) — same invariant as per_sample_band_weights.
   function tf_neg_leak_loss(ŷ, y; nT_neg::Int, thresh::Float32=1f-3)
       nT_neg <= 0 && return 0f0
       ŷp = max.(ŷ, 0f0);  yp = max.(y, 0f0)
       eps = 1f-6
       pred_negfrac = sum(ŷp[1:nT_neg, :, :], dims=1) ./ (sum(ŷp, dims=1) .+ eps)
       true_negfrac = sum(yp[1:nT_neg, :, :], dims=1) ./ (sum(yp, dims=1) .+ eps)
       gate = true_negfrac .< thresh          # Bool array from data — Zygote-safe
       return sum(pred_negfrac .* gate) / max(1, sum(gate))
   end
   ```

   Note: output-grid convention is bins `1:nT_neg` ↔ τ ∈ [−nT_neg·dt_out, 0), see the
   grid construction in `load_rubin_data.jl` and `tf_lag_grid_like` (DCNN.jl, near
   `tf_moment_loss` at line 1562). The gate threshold `1f-3` = "less than 0.1% of mass at
   negative lags counts as none".

2. In `tf_prediction_loss`, kwarg `neg_penalty_weight::Float32=0.0f0`:

   ```julia
   if neg_penalty_weight > 0 && nT_neg > 0
       ŷ_primary = truncate_tf_prediction(primary_tf_output(ŷ_pred), y)
       L += neg_penalty_weight * tf_neg_leak_loss(ŷ_primary, y; nT_neg=nT_neg)
   end
   ```

   `nT_neg` is already a kwarg of `tf_prediction_loss` — no new plumbing for it.

3. Thread `neg_penalty_weight` through the same chain (flag `--neg_penalty_weight`,
   config, resume, printout, smoke mirror). Constant, not decayed.

### Recommended value

The penalized quantity is a mass *fraction* (vb: ~0.01 for AD). To make a 0.01 leak cost
about as much as ~0.5% of the loss, **start at `neg_penalty_weight = 1.0`** (contribution
≈ 0.01 ≈ 0.3%). This term is intentionally tiny in loss magnitude — it targets a specific
qualitative artifact, and the gradient it produces on the offending bins is what matters,
not its share of the total.

### Checks before proceeding

- **C3.1 — Zero-weight bit-identity** (as C1.2).
- **C3.2 — Gate correctness.** Unit check in the REPL: build `y` with one sample having
  10% negative-lag mass and one with none; confirm the loss is nonzero only via the
  no-neg-mass sample and that `gradient` w.r.t. `ŷ` is zero on the gated-out sample's
  negative bins.
- **C3.3 — Behavioral target.** After Run A: AD predicted neg-mass (Part 6 tooling)
  drops from ~1.0% toward ≤0.2%, without the gauss/exp *true* negative-lag samples'
  W1 regressing (the tool reports `has_neg_lag` subsets — watch `exponential/gaussian
  has_neg_lag=True` W1, vb baselines 1.98/1.91 d).

### Pitfall

If negative-lag recovery on true-neg-lag samples degrades, the penalty is bleeding
through the gate — raise `thresh` to `1f-2` before reducing the weight (the gate, not
the magnitude, is the more likely culprit).

---

## Part 4 — Continuous chromatic amplitude scaling in `generate_toy_data.jl`

### The defect being fixed

`simple_chromatic_scale_factors` (generate_toy_data.jl:801) computes
`s_b = (λ_b/λ_u)^(4/3)` per band. This single factor does **two** jobs:

1. **Delay stretch** — `generate_simple_tf` (line 864) scales `τ_center`/`σ` (gaussian)
   or `τ_onset`/`τ_scale` (exponential) by `s_b`. This is correct thin-disk-like behavior
   and stays.
2. **Area ratio** — because the raw shapes are unit-peak, band b's integral is ∝ `s_b`,
   so after `normalize_tf_reference_band!` the band-sum ratio y/u ≈ 2.645^(4/3) ≈ 3.66.
   The comment at line 894–896 claims this "mimics real AD TFs" — it does not: the real
   AD pool (post the 2026-07-11 normalization fix) has y/u = **0.94 ± 0.37**.

Result: band-amplitude ratio is bimodal by family (≈3.7 vs ≈0.94), so the CNN learns it
as a family classifier instead of a continuous physical quantity. Fix: keep delay
scaling; draw the **area exponent** β continuously per sample.

### How

1. **New function** next to `simple_chromatic_scale_factors`:

   ```julia
   # Per-band AREA factors A_b = (λ_b/λ_u)^β, decoupled from the λ^(4/3) delay stretch.
   # β spans measured AD behavior (y/u ≈ 0.94±0.37 ⇒ β ≈ 0 ± 0.3) through the legacy
   # pure-4/3 scaling (y/u ≈ 3.7).
   function simple_chromatic_amp_factors(n_λ::Int, β::Float64;
                                          λ_array::Union{Vector{Float64},Nothing}=nothing)
       (isnothing(λ_array) || length(λ_array) != n_λ) && return ones(Float64, n_λ)
       λ_ref = λ_array[1]
       A = [(λ / λ_ref)^β for λ in λ_array]
       A[1] = 1.0
       clamp!(A, 0.2, 6.0)
       return A
   end
   ```

   Deliberately **no** monotone-nondecreasing enforcement (unlike the delay factors at
   lines 817–821): real AD area ratios can decrease with λ (β < 0).

2. **New globals + CLI flags** (defaults section ~line 64 and arg parsing ~line 142,
   following the `--simple_chromatic_jitter_sigma` pattern):

   ```julia
   amp_beta_min = -0.4    # AD-like lower edge
   amp_beta_max = 4/3     # legacy pure-4/3 upper edge
   ```

   flags `--amp_beta_min` / `--amp_beta_max`; validation `amp_beta_min <= amp_beta_max`
   near the `simple_chromatic_jitter_sigma < 0` check (line 175); echo both in the
   startup config printout (~line 278). **These defaults change generation behavior by
   design** — Kirk explicitly wants all samples continuous. Legacy behavior is
   recoverable with `--amp_beta_min 1.3333333333333333 --amp_beta_max 1.3333333333333333`.

3. **Sample β and apply it** in `build_toy_simple_tf_setup` (line 902):
   - `β = amp_beta_min + rand(amp_rng) * (amp_beta_max - amp_beta_min)` where `amp_rng`
     is a **side RNG derived deterministically from `(seed, sample_idx)`** (e.g.
     `MersenneTwister(hash((seed, sample_idx, :amp_beta)))` created in the generation
     loop and passed down, or β drawn in the loop and passed as a kwarg). **Do NOT draw
     β from the main per-sample `rng`** — an extra `rand(rng)` call shifts the random
     stream for every subsequent draw (neg-lag roll, driving lightcurve, cadence),
     which would make checks C4.1 and C4.5 fail and would prevent regenerating
     otherwise-identical datasets with a different β range.
   - `amp_factors = simple_chromatic_amp_factors(n_bands, β; λ_array=BAND_WAVELENGTHS)`
   - Pass `amp_factors` into `generate_simple_tf` as a new kwarg, and add `amp_beta=β`
     to the returned NamedTuple (line 923–930).

4. **Inside `generate_simple_tf`** (line 864), signature gains
   `amp_factors::Vector{Float64}=ones(n_λ)`. After the per-band shape loop **including**
   the `sum(Ψ[:, b]) == 0.0 → Ψ[1, b] = 1.0` fallback (lines 889–891), and **before**
   `normalize_tf_reference_band!(Ψ)` (line 897):

   ```julia
   for b in 1:n_λ
       Ψ[:, b] .*= amp_factors[b] / scale_factors[b]
   end
   ```

   Why exact: unit-peak stretched shapes have area ∝ `scale_factors[b]` (gaussian:
   σ_b√(2π̄); exponential: τ_scale_b), so multiplying by `A_b/s_b` makes area ∝ `A_b`
   precisely, and `normalize_tf_reference_band!` then anchors u to 1 while preserving
   the A_b ratios. Update the now-wrong comment at lines 894–896 to describe β.

5. **Metadata.** In the per-sample write block (near `f["$prefix/has_neg_lag"]`,
   line 1526): `f["$prefix/chromatic_amp_beta"] = amp_beta` where `amp_beta` is the
   value carried from `simple_setup.amp_beta` for gaussian/exponential samples and
   `NaN` for AD samples (AD amplitudes come from physics, set `amp_beta = NaN` in the
   AD branch at line 1391–1420). In the global metadata block (near
   `f["metadata/simple_chromatic_jitter_sigma"]`, line 1351) add
   `metadata/amp_beta_min` and `metadata/amp_beta_max`.

6. **What must NOT change:** `simple_tf_effective_support` (line 848) — it computes the
   τ grid extent from the *delay* factors only; amplitude scaling doesn't move support.
   And `convolve_with_tf` (line 962) — it normalizes each band's kernel to sum 1 (lines
   973–976) before convolving, so **the lightcurves are provably unaffected by this
   change**. Only the stored CNN targets (`Ψ_AD` etc.) change. State this in the commit
   message: it is the reason the change is safe and the reason W1 (mass-normalized)
   remains cross-dataset-comparable while raw MSE does not.

### Checks before proceeding

- **C4.1 — Legacy reproduction.** BEFORE making any edits, generate a 200-sample
  baseline set with the current code (`--seed 42`, `--ad_frac 0` for speed — Part 4
  doesn't touch the AD path). After the edits, generate with the same flags plus
  `--amp_beta_min 1.3333333333333333 --amp_beta_max 1.3333333333333333`. With β pinned
  to 4/3 and jitter 0, `A_b/s_b = 1` exactly (no clamp engages: ratios 1.44–3.66 all in
  [0.2,6] and monotone), so the stored TF arrays must agree to ~1e-10 (tiny float noise
  from the extra ×1.0 multiply is acceptable; structural differences are not). This only
  holds if the side-RNG requirement in step 3 was respected.
- **C4.2 — Ratio continuum.** Generate 500 samples with default β range and 50%/25%/25%
  AD/gauss/exp (the production mix), then histogram per-sample y/u target-sum ratios
  (`sum(Ψ[6,:])/sum(Ψ[1,:])` from the stored per-sample TF arrays). Requirements: the
  simple-family ratios form a continuum ≈ [0.7, 3.7] (β∈[−0.4,4/3] ⇒ 2.645^β), they
  **overlap** the AD samples' ratio distribution, and there is no gap between modes.
- **C4.3 — Normalization invariant.** `julia --project=. challenge/check_tf_normalization.jl <newfile.jld2>`
  passes (u band sums to 1, ratios preserved).
- **C4.4 — Loader round-trip.** Load the 500-sample file through `loadRubinData` and
  confirm the reported "TF sum per band" line shows u = `y_scale` and *sample-averaged*
  ratios strictly between the old AD-only (~0.94) and old simple-only (~3.7) extremes.
- **C4.5 — Lightcurve amplitude imprinting (updated 2026-07-21).** For one fixed
  driver and TF shape, change only a band's area. The raw fractional response
  must scale exactly and the centered magnitude variability must change
  monotonically. Identical light curves indicate the old cancellation bug.

### Pitfalls

- The `clamp!(A, 0.2, 6.0)` combined with the existing jitter on *delay* factors means
  y/u area ratios are not exactly `2.645^β` — the metadata β is the draw, not the
  realized ratio. The Part 6 tool measures realized ratios; don't conflate them.
- `challenge/generate_test_data.jl` and `challenge/generate_crossed_pools.jl` have their
  own simple-TF code paths (older pipeline). **This plan changes only
  `generate_toy_data.jl`** (the production generator). Porting to the challenge pipeline
  is out of scope; note it in the commit message.

---

## Part 5 — Config/compat plumbing summary (applies to Parts 1–3)

Checklist per new scalar (`w1_weight`, `logtail_weight`, `logtail_eps`,
`neg_penalty_weight`) — grep `moment_mean_weight` for the canonical example of each row:

| Location | What |
|---|---|
| DCNN.jl `tf_prediction_loss` | kwarg + guarded term |
| DCNN.jl `loss_weighted_smooth` / `_scheduled` | kwarg pass-through |
| DCNN.jl `loss_dual_head` / `_scheduled` | kwarg pass-through |
| DCNN.jl `trainModel!` signature + closure (2123/2136) | kwarg pass-through |
| DCNN.jl `trainModel_dual!` signature + closure (1299/1316) | kwarg pass-through |
| train_rubin.jl defaults block (~186) | default `0.0` (`logtail_eps`: `1e-2`) |
| train_rubin.jl flag parsing (~239) | `Float32(parse(Float64, ...))` pattern |
| train_rubin.jl resume block (~325) | `haskey(cfg, ...)` guarded restore |
| train_rubin.jl config `jldsave` (~384) | save the value |
| train_rubin.jl printout (~432) | one line, e.g. `new terms: w1=… logtail=…(ε=…) negpen=…` |
| train_rubin.jl both trainer call sites (~640, ~669) | pass kwarg |
| smoke_test_rubin.jl | mirror flag parse + pass at both loss/train call sites (lines 42–52, 206, 240) |

Final gate for this part: **C5.1** — run the full smoke test
(`julia --project=. smoke_test_rubin.jl challenge/test_rubin_100.jld2 --drw_cache smoke_drw_cache.h5`)
with all defaults (terms off) → `SMOKE TEST PASSED ✓` and losses identical to pre-change;
then once with `--w1_weight 0.2 --logtail_weight 0.1 --neg_penalty_weight 1.0` → passes
with finite losses.

---

## Part 6 — Per-subset verification tooling (the acceptance test)

### What

Port the 2026-07-18 ad-hoc analysis into the repo as **`analyze_per_subset.py`** so every
retrain gets the same AD-focused report. Python + h5py (already used by
`challenge/preprocess_drw.py`-era tooling; JLD2 files read fine through h5py).

### Inputs / interface

```
python3 analyze_per_subset.py <model_dir> <dataset.jld2> [--seed 42] [--train_frac 0.8] [--batch_size 64] [--dt_out 0.5] [--nT_neg 60]
```

`<model_dir>` must contain `ensemble_predictions.jld2` with datasets
`predictions`, `testY`, `sigmas` shaped `(n_test_rows, 6, nT_out)` (h5py view of the
Julia `(nT_out, 6, n)` arrays — axis order is reversed relative to Julia; verify with
`f['testY'].shape` before indexing).

### Critical implementation detail — reproducing the test-row → sample-id map

`loadRubinData` (load_rubin_data.jl:474–479) splits with:

```julia
rng = MersenneTwister(seed + 99)
sample_perm = Random.shuffle(rng, 1:n_samples)
test ids = sample_perm[floor(Int, n_samples*trainFrac)+1 : end]     # n_augment == 1
```

Julia's `MersenneTwister`/`shuffle` is **not** reproducible from Python. The tool must
therefore shell out once:

```python
subprocess.run(["julia", "--project=.", "-e",
  f'using Random; rng=MersenneTwister({seed}+99); p=Random.shuffle(rng,1:{n});'
  f'foreach(x->println(x), p[{n_train}+1:end])'], capture_output=True, ...)
```

(cache the result next to the predictions file as `test_ids.txt`). Then: predictions row
`i` (0-based) ↔ `test_ids[i]`; the eval `DataLoader` uses `partial=false` with the
training batch size, so **rows = floor(n_test / batch_size) * batch_size** (vb: 9984 of
10000) — truncate `test_ids` accordingly. Validated mapping: with seed 42 / 50000
samples, test rows 234, 5702, 3380, 1548 → samples 14261, 34783, 22559, 26369 (these are
the sample IDs printed on the vb `sample_inversions` diagnostic plots — a permanent
regression check, assert them when `--seed 42` and n=50000).

### Report sections (all computed on `max(x,0)` arrays; τ grid = `(arange(nT_out)-nT_neg)*dt_out`)

1. **W1 per family per band** (mass-normalized CDF distance × dt_out) + all-band mean.
2. **Matched-delay W1**: y-band W1 binned by *true* y-band mean delay
   ([0,5), [5,10), [10,20), [20,40) d) per family; same for u band ([0,2), [2,5), [5,10)).
3. **Tail-mass allocation** (y band): predicted vs true mass fraction in τ∈[40,80) and
   [80,200) d, per family.
4. **Negative-lag leakage**: predicted mass fraction at τ<0 for samples with true
   neg-fraction < 1e-4, per family (u band).
5. **Amplitude-ratio recovery**: per family, corr(pred, true) and mean±std of y/u
   band-sum ratio. If the dataset stores `chromatic_amp_beta` (Part 4 datasets), also
   report ratio-recovery corr binned by β.
6. **Attribute splits within AD**: W1 quartiles by `log_mass`, `driving_std_mag`,
   `redshift`, `rubin_m0`; W1 by `has_blr` and `driving_psd_type`.
7. **σ sanity**: NaN fraction of `sigmas` (prints a loud warning when 100% — the
   n_ensemble=1 case).

Per-sample attributes come from `f['samples'][str(sid)][key][()]` — keys `shape_type`,
`redshift`, `log_mass`, `has_blr`, `has_neg_lag`, `driving_psd_type`, `driving_std_mag`,
`rubin_m0`. **Guard every read with `if key in group`** (e.g. `driving_tau` exists only
for DRW-driving samples) and decode bytes → str.

### vb reference numbers (regression baselines the tool should print alongside)

| Metric | vb value |
|---|---|
| all-band W1: AD / gauss / exp | 1.900 / 1.257 / 1.232 d |
| y-band W1 @ true delay 20–40 d: AD / gauss / exp | 4.39 / 2.11 / 2.33 d |
| AD y-band tail mass pred vs true, [40,80) | 0.149 vs 0.119 (all-AD stacked: 0.146 vs 0.099) |
| AD y-band tail mass pred vs true, [80,200) | 0.006 vs 0.022 |
| AD u-band neg-lag leakage | 0.010 (gauss/exp: 0.0003) |
| y/u ratio corr: AD / gauss / exp | 0.11 / 0.15 / −0.15 |
| AD W1 by log_mass quartile | 1.03 / 1.68 / 2.32 / 2.58 d |

### Check

**C6.1** — running the tool on the vb model dir + v1 dataset reproduces the table above
to the printed precision. This validates the split map, axis order, and every formula
before the tool is ever used to judge a new run.

---

## Part 7 — Experiment ladder (attribution protocol)

Run these **in order**; each isolates one change. All runs: 50k DDF 10yr config, seed 42,
`--band_weight per_sample`, autostop on W1 — i.e. the vb SLURM template with additions.

### Run A — new loss terms, existing v1 dataset

```
--w1_weight 0.2 --logtail_weight 0.1 --neg_penalty_weight 1.0 --epochs 100 --batch_size 64
```

on `toy_data_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_trueadredshift_mixeddriving_blr_10yr_v1.jld2`.
Baseline: vb (val W1 1.572; AD subset 1.90). Isolates the loss effect.

**Accept if:** AD all-band W1 improves ≥ 5% (< 1.80) **or** the two qualitative targets
move decisively (tail [80,200) fraction ≥ 2×, neg-leak ≤ 0.2%) with overall val W1 within
±2% of 1.572. **Reject / iterate if:** overall val W1 regresses > 2% → halve all three
weights and rerun once before abandoning a term (drop terms one at a time to attribute).

### Run B — regenerate v2 dataset with continuous β, retrain Run-A winner

Regenerate on Alpine with the Part 4 defaults →
`..._blr_10yr_v2.jld2` (record `--amp_beta_min/max` in the filename or a sidecar note).
Retrain with the accepted Run-A loss config. Compare with Part 6 on **both** datasets'
own test splits.

**Comparability warning:** W1 and all shape metrics are comparable across v1/v2 (mass-
normalized). Raw MSE and the scheduled loss are **not** (the amplitude task changed).
Judge Run B on: amplitude-ratio recovery corr (expect a real increase above ~0.1 for
simple families — this is the headline success metric for Part 4), AD W1 (should not
regress; may improve via freed capacity), and no gauss/exp W1 regression > 5%.

### Config bump (fold into whichever run goes second)

`--max_channels 32 --n_ensemble 3`. Motivation: vb used maxChannels=16 (7.5 MB model) on
an A100 with a 0.2 d train/val gap (capacity-limited regime), and n_ensemble=1 makes
every saved sigma NaN (`std` over one member — `ensemblePredict`, DCNN.jl:2353).
n_ensemble=3 restores finite sigmas until the flow head (companion plan) supersedes them.
Budget: ~3× the vb 6 h walltime at 16ch; 32ch roughly doubles per-epoch cost — request
≥ 48 h walltime or train members as separate SLURM array tasks with `--member_start`.

### Bookkeeping

For every run, save the Part 6 report (`analyze_per_subset.py ... > model_dir/subset_report.txt`)
and append one row (run name, dataset, weights, val W1, AD W1, tail fractions, neg-leak,
ratio corr) to a results table in `PROJECT_STATE.md`.

---

## Appendix — deferred ideas (not worked here)

- **AD high-mass / y-band τ rebalance:** AD pool balancing currently bins by u-band rest
  mean delay (`build_ad_balance_info`, generate_toy_data.jl:1195). The hardest samples
  are the high-mass quartile (W1 2.58 vs 1.03). Option: balance on y-band observer delay
  or oversample `log_mass > 8.8`. Deferred until Runs A/B land (loss terms may already
  close part of this gap).
- **BLR-fraction auxiliary head:** BLR contamination costs +0.34 d on AD. The dataset
  stores `Ψ_BLR` and `blr_fractions` per sample; a third decoder head predicting
  `blr_fractions` (mirroring `drv_decoder`) would push the encoder to disentangle the
  contaminant explicitly. Larger change (loader must return a 4th tensor); defer.
- **Explicitly out of scope** (decided 2026-07-18): physics-parameterized decoders
  (project stays data-only) and redshift conditioning (challenge provides no z; measured
  W1 is flat in z, so agnosticism is free).
