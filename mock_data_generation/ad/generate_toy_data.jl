#!/usr/bin/env julia
"""
    generate_toy_data.jl

    Despite the legacy name, this is the PRODUCTION training-data generator for
    the Rubin/LSST profile datasets (the 50k WFD/DDF 1/3/10yr runs launched via
    run_generate_profile_datasets.sh). It grew out of the original 5-class toy
    experiment and now supports:

    - Mixed TF classes: real Novikov-Thorne AD TFs (τ-balanced in-memory pool,
      optional true-redshift sampling) + chromatic Gaussian/exponential shapes
      with λ^(4/3) delay scaling, independently sampled area ratios, and a
      negative-lag fraction
    - `--rubin_pipeline`: real per-profile parquet cadences (WFD/DDF), real
      mean-magnitude catalogs sampled from the WFD/DDF template lightcurves,
      m5-based photometric noise, and an optional dense-observation fraction
    - Profile variability scaling and calibration diagnostics. Pre-amplitude-
      fix WFD/DDF scale constants are intentionally not reused; see
      evaluation/ad/calibrate_variability_targets.jl.
    - Mixed mass-linked driving (DRW / broken power-law), observer-frame τ
      balancing, and BLR contamination of a configurable sample fraction
    - Reference-band-normalized CNN targets (u-band sum 1, inter-band amplitude
      ratios preserved; see RUBIN_CRITICAL_NORMALIZATION_FIX.md)

    The older mock_data_generation/ad/generate_test_data.jl + generate_rubin_observations.jl
    pipeline remains for the crossed-design pools and the 10k-chromatic lineage,
    but lacks the profile mean-mag/variability calibration above.

    Output is a JLD2 file compatible with loadRubinData.

    Legacy toy mode (no --rubin_pipeline) still works: dense 1-day observations,
    5 Gaussian classes by default or --continuous for continuous τ sampling.

    Usage:
        julia mock_data_generation/ad/generate_toy_data.jl <output.jld2> [--n_samples N] [--seed S] [--rubin_pipeline]
        (see run_generate_profile_datasets.sh for the full production flag set)
"""

if isempty(ARGS) || startswith(ARGS[1], "--")
    error("Pass an explicit output path as the first argument; generated datasets are not written to an implicit working-directory location.")
end

using JLD2, Random, Statistics, FFTW, PythonCall, Interpolations, DSP

# ---------------------------------------------------------------------------
# PythonCall conversion policy (migrated from PyCall 2026-07-24)
#
# A value returned from Python is a `Py` until `pyconvert`ed. Convert ONCE, at
# the boundary, to a concrete Julia type; never let a `Py` reach JLD2.
#
#   Python -> Julia:  pyconvert(Vector{Float64}, ·), pyconvert(Int, ·),
#                     pyconvert(Float64, ·), pyconvert(Vector{Int}, ·),
#                     pyconvert(Vector{String}, ·), pyconvert(String, ·)
#                     NOTE: `Float64.(::Py)` does NOT work — use pyconvert.
#   Julia -> Python:  Vector/Matrix{Float64} pass as-is (zero-copy, shape kept);
#                     Dict{String,Float64} -> `pydict(d)` ALWAYS (a bare `Py(d)`
#                     is a juliacall.DictValue and the Python side indexes with
#                     str keys); Vector{Int} used as a Python iterable ->
#                     `pylist(v)`; scalars/Strings as-is.
#   `getproperty`, `getindex` and call syntax all work on a `Py`, so nested
#   accesses like `py_result[band]["t"]` need no restructuring.
#   Never write `if py` on a `Py` (calls `__bool__`; numpy arrays raise) — use
#   `isnothing(...)` for the Nothing-vs-Py sentinel checks.
#
# Deliberate exception: `cadence_spec` stays an unconverted `Py` so Python
# receives its own original numpy arrays back (no float round-trip, no
# rebuilding 6 bands x 2 arrays per backoff iteration). It must not outlive the
# sample loop iteration and must never be serialized.
# ---------------------------------------------------------------------------

include(joinpath(@__DIR__, "../../src/shared/forward_response.jl"))
using .ForwardResponse

# AD transfer functions (loaded on demand)
const AD_MODULE_PATH = joinpath(@__DIR__, "../../src/ad/ADtransfer.jl")
const CHALLENGE_DIR  = normpath(joinpath(@__DIR__, "../../src/ad"))
const CADENCE_PATH   = get(ENV, "DCNN2_WFD_CADENCE_PATH",
                           joinpath(@__DIR__, "../../data/reference/fromWeixiang/lsst_cadence.parquet"))
const DDF_CADENCE_PATH = get(ENV, "DCNN2_DDF_CADENCE_PATH",
                             joinpath(@__DIR__, "../../data/reference/fromWeixiang/lsst_cadence_ddf.parquet"))
const WFD_TEMPLATE_DIR = get(ENV, "DCNN2_WFD_TEMPLATE_DIR",
                             joinpath(@__DIR__, "../../data/reference/challenge/WFD/WFD_10year"))
const DDF_TEMPLATE_DIR = get(ENV, "DCNN2_DDF_TEMPLATE_DIR",
                             joinpath(@__DIR__, "../../data/reference/challenge/DDF/DDF_10year"))
const DRIVING_MODULE_PATH = joinpath(@__DIR__, "../../src/shared/driving.jl")
include(DRIVING_MODULE_PATH)

# ── Configuration ────────────────────────────────────────────────────────────
output_path = ARGS[1]
n_per_class       = 200
seed              = 42
sparse_mode       = false
continuous_mode   = false
n_samples_override = nothing
obs_frac          = nothing   # fraction of time points observed (overrides sparse/dense)
tau_min           = 3.0       # continuous mode: min τ_center (days)
tau_max           = 100.0     # continuous mode: max τ_center (days)
exp_frac          = 0.0       # fraction of samples with exponential TFs (0=all Gaussian)
ad_frac           = 0.0       # fraction of samples with real AD TFs from ADtransfer.jl
ad_nsrc           = 1000      # spatial grid resolution for AD TF generation
ad_smooth_σ       = 0.5       # Gaussian smoothing σ in days (0=no smoothing)
ad_log_mass_min   = 7.5       # AD param: min log10(M/Msun)
ad_log_mass_max   = 9.5       # AD param: max log10(M/Msun)
ad_balance        = true      # balance AD draws across mean-delay bins instead of sampling the pool uniformly
ad_balance_bins   = 12        # number of mean-delay bins for balanced AD sampling
rubin_pipeline_mode = false   # apply the Rubin cadence/noise pipeline via lsst_pipeline.py
cadence_profile    = "wfd"    # one of: parquet, wfd, ddf
redshifted_mode   = false     # sample toy redshifts and keep TF targets in observer frame
redshift_rate     = 2.0       # truncated exponential P(z) ∝ exp(-rate*z)
redshift_max      = 2.0       # cap for toy redshift experiment
observer_balance_mode = false # interpret tau_min/tau_max as observer-frame targets when redshifted
mixed_driving_mode = false    # use realistic 50/50 DRW + broken-power-law driving mix
true_ad_redshift_mode = false # generate AD TFs at nonzero redshift inside ADtransfer
blr_fraction      = 0.0       # fraction of samples with BLR contamination
latent_steps_per_day = 1      # latent simulator cadence before Rubin downsampling
simple_neg_lag_fraction = 0.0 # fraction of simple (gaussian/exponential) shapes with negative lags
simple_chromatic_jitter_sigma = 0.0 # lognormal jitter on λ^(4/3) simple-shape scaling
# Continuous chromatic AREA exponent β for the simple (gaussian/exponential)
# shapes. Recentred 2026-07-24: the old range [-0.4, 4/3] had mean +0.467, which
# made the toy half of the dataset get MORE variable toward the red (y/u ≈ 1.57)
# while both the AD physics (y/u ≈ 0.89) and the data-challenge DDF sample
# (y/u ≈ 0.83) get LESS variable. Its upper edge of 4/3 was the λ^(4/3) *delay*
# exponent reused as an *amplitude* exponent, which has no physical basis.
# The width is deliberately unchanged — that spread is the amplitude signal the
# network recovers — only the centre moved, to -0.26, chosen so the 50/50
# AD + toy mixture reproduces the challenge tilt. See ledger entry A24 in
# docs/llm_history/RESEARCH_HISTORY.md.
amp_beta_min      = -1.13     # continuous chromatic AREA exponent β, lower edge
amp_beta_max      = 0.61      # continuous chromatic AREA exponent β, upper edge
variability_scale = NaN       # multiplicative scale applied to the latent driving amplitude
mean_mag_profile  = ""        # if set (wfd|ddf), overrides cadence_profile for mean-mag sampling
dense_obs_frac    = 0.0       # fraction of Rubin-pipeline samples assigned denser cadence realizations
dense_obs_target_max = 0.20   # max target mask occupancy on the 1-day CNN grid for dense samples

for i in 1:length(ARGS)
    if ARGS[i] == "--n_per_class" && i < length(ARGS)
        global n_per_class = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--seed" && i < length(ARGS)
        global seed = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--sparse"
        global sparse_mode = true
    elseif ARGS[i] == "--continuous"
        global continuous_mode = true
    elseif ARGS[i] == "--n_samples" && i < length(ARGS)
        global n_samples_override = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--obs_frac" && i < length(ARGS)
        global obs_frac = parse(Float64, ARGS[i+1])
        global sparse_mode = true   # obs_frac implies sparse
    elseif ARGS[i] == "--tau_min" && i < length(ARGS)
        global tau_min = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--tau_max" && i < length(ARGS)
        global tau_max = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--exp_frac" && i < length(ARGS)
        global exp_frac = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--ad_frac" && i < length(ARGS)
        global ad_frac = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--ad_nsrc" && i < length(ARGS)
        global ad_nsrc = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--ad_log_mass_min" && i < length(ARGS)
        global ad_log_mass_min = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--ad_log_mass_max" && i < length(ARGS)
        global ad_log_mass_max = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--ad_balance_bins" && i < length(ARGS)
        global ad_balance_bins = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--no_ad_balance"
        global ad_balance = false
    elseif ARGS[i] == "--rubin_pipeline"
        global rubin_pipeline_mode = true
    elseif ARGS[i] == "--cadence_profile" && i < length(ARGS)
        global cadence_profile = lowercase(ARGS[i+1])
    elseif ARGS[i] == "--redshifted"
        global redshifted_mode = true
    elseif ARGS[i] == "--redshift_rate" && i < length(ARGS)
        global redshift_rate = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--redshift_max" && i < length(ARGS)
        global redshift_max = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--observer_balance"
        global observer_balance_mode = true
    elseif ARGS[i] == "--mixed_driving"
        global mixed_driving_mode = true
    elseif ARGS[i] == "--true_ad_redshift"
        global true_ad_redshift_mode = true
    elseif ARGS[i] == "--blr_fraction" && i < length(ARGS)
        global blr_fraction = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--latent_steps_per_day" && i < length(ARGS)
        global latent_steps_per_day = parse(Int, ARGS[i+1])
    elseif ARGS[i] == "--simple_neg_lag_fraction" && i < length(ARGS)
        global simple_neg_lag_fraction = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--simple_chromatic_jitter_sigma" && i < length(ARGS)
        global simple_chromatic_jitter_sigma = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--amp_beta_min" && i < length(ARGS)
        global amp_beta_min = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--amp_beta_max" && i < length(ARGS)
        global amp_beta_max = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--variability_scale" && i < length(ARGS)
        global variability_scale = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--mean_mag_profile" && i < length(ARGS)
        global mean_mag_profile = lowercase(ARGS[i+1])
    elseif ARGS[i] == "--dense_obs_frac" && i < length(ARGS)
        global dense_obs_frac = parse(Float64, ARGS[i+1])
    elseif ARGS[i] == "--dense_obs_target_max" && i < length(ARGS)
        global dense_obs_target_max = parse(Float64, ARGS[i+1])
    end
end

if true_ad_redshift_mode
    global redshifted_mode = true
end
if observer_balance_mode
    global redshifted_mode = true
end

# Validate fractions
if ad_frac + exp_frac > 1.0
    error("ad_frac ($ad_frac) + exp_frac ($exp_frac) must be ≤ 1.0")
end
if !(0.0 <= blr_fraction <= 1.0)
    error("blr_fraction ($blr_fraction) must lie in [0, 1]")
end
if latent_steps_per_day < 1
    error("latent_steps_per_day ($latent_steps_per_day) must be >= 1")
end
if !(0.0 <= simple_neg_lag_fraction <= 1.0)
    error("simple_neg_lag_fraction ($simple_neg_lag_fraction) must lie in [0, 1]")
end
if simple_chromatic_jitter_sigma < 0
    error("simple_chromatic_jitter_sigma ($simple_chromatic_jitter_sigma) must be >= 0")
end
if amp_beta_min > amp_beta_max
    error("amp_beta_min ($amp_beta_min) must be <= amp_beta_max ($amp_beta_max)")
end
if !isnan(variability_scale) && variability_scale <= 0
    error("variability_scale ($variability_scale) must be > 0")
end
if !(cadence_profile in ("parquet", "wfd", "ddf"))
    error("cadence_profile ($cadence_profile) must be one of parquet, wfd, ddf")
end
if mean_mag_profile != "" && !(mean_mag_profile in ("parquet", "wfd", "ddf"))
    error("mean_mag_profile ($mean_mag_profile) must be one of parquet, wfd, ddf")
end
if !(0.0 <= dense_obs_frac <= 1.0)
    error("dense_obs_frac ($dense_obs_frac) must lie in [0, 1]")
end
if !(0.0 < dense_obs_target_max <= 1.0)
    error("dense_obs_target_max ($dense_obs_target_max) must lie in (0, 1]")
end
if dense_obs_frac > 0 && !rubin_pipeline_mode
    error("--dense_obs_frac requires --rubin_pipeline because dense cadence views are built from parquet templates")
end
const effective_mean_mag_profile = mean_mag_profile == "" ? cadence_profile : mean_mag_profile

const nT         = 3653
const t_max_days = 3652.5
const dt_seconds = 60.0
const dt_days    = dt_seconds / 86400.0

const BAND_NAMES       = ["u", "g", "r", "i", "z", "y"]
const BAND_WAVELENGTHS = [3671.0, 4827.0, 6223.0, 7546.0, 8691.0, 9712.0]
const λ_ref            = 3671.0   # u-band as reference
const SAT_LIMIT        = 15.5
const FAINT_LIMIT      = 24.5
const PROFILE_SIGMA_EXCESS_TARGETS = Dict(
    "wfd" => [0.0656, 0.0655, 0.0617, 0.0574, 0.0556, 0.0550],
    "parquet" => [0.0656, 0.0655, 0.0617, 0.0574, 0.0556, 0.0550],
    "ddf" => [0.0689, 0.0664, 0.0640, 0.0614, 0.0604, 0.0574],
)
# Recalibrated 2026-07-24 against PROFILE_SIGMA_EXCESS_TARGETS on the 10-year
# baseline, AFTER the amp_beta_min/max recentring above (the beta change lowers
# the toy half's band areas, so any scale calibrated against the old prior is
# stale). Measured from merged 4x200 (DDF) / 3x200 (WFD) 10-year smoke sets:
# worst-band deviation 8.5% (DDF) and 3.8% (WFD); positivity limiter <= 0.5%.
# The previous 0.35 was picked from a 100-sample pilot and undershot the
# targets by ~35% at DDF. See ledger entry A24 in docs/llm_history/RESEARCH_HISTORY.md.
const PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES = Dict(
    "wfd" => 0.51,
    "parquet" => 0.51,
    "ddf" => 0.53,
)

# TF class definitions: Gaussian peaks at these lag centers (days)
const TF_CENTERS = [5.0, 15.0, 30.0, 50.0, 80.0]
const TF_WIDTHS  = [2.0,  4.0,  6.0,  8.0, 10.0]   # σ in days

n_classes   = length(TF_CENTERS)
n_samples   = !isnothing(n_samples_override) ? n_samples_override : n_classes * n_per_class
n_bands     = length(BAND_NAMES)
display_variability_scale = isnan(variability_scale) ? PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES[cadence_profile] : variability_scale
variability_scale_source = isnan(variability_scale) ? "ampfix_smoke_calibrated_default_0p35" : "cli_override"

println("Toy dataset generation")
if continuous_mode
    gauss_pct = round(Int, (1 - exp_frac - ad_frac) * 100)
    parts = String[]
    if gauss_pct > 0; push!(parts, "$(gauss_pct)% Gaussian"); end
    if exp_frac > 0; push!(parts, "$(round(Int, exp_frac*100))% exponential"); end
    if ad_frac > 0; push!(parts, "$(round(Int, ad_frac*100))% AD (Novikov-Thorne)"); end
    shape_str = length(parts) > 1 ? "mixed ($(join(parts, ", ")))" : parts[1]
    println("  Mode:         continuous $shape_str (τ ∈ [$tau_min, $tau_max] days, σ/τ ∈ [0.15, 0.35])")
    if ad_frac > 0
        println("  AD sampling:  $(ad_balance ? "τ-balanced over $ad_balance_bins bins" : "uniform from accepted AD pool")")
    end
else
    println("  Classes:      $n_classes (centers at $TF_CENTERS days)")
    println("  Per class:    $n_per_class")
end
println("  Total:        $n_samples")
println("  Bands:        $n_bands")
obs_str = if !isnothing(obs_frac)
    "$(round(Int, obs_frac*100))% random coverage"
elseif rubin_pipeline_mode
    if dense_obs_frac > 0
        "$(uppercase(cadence_profile == "ddf" ? "DDF" : "WFD")) cadence parquet + photometric noise " *
        "(native $(round(Int, (1 - dense_obs_frac) * 100))% / dense $(round(Int, dense_obs_frac * 100))%, dense target ≤ $(round(Int, dense_obs_target_max * 100))% mask coverage)"
    else
        cadence_profile == "ddf" ? "DDF cadence parquet + photometric noise" :
                                   "WFD cadence parquet + photometric noise"
    end
elseif sparse_mode
    "Rubin-like cadence (~3.5%)"
else
    "dense daily (100%)"
end
println("  Observations: $obs_str")
if rubin_pipeline_mode
    println("  Mean mags:    empirical $(uppercase(effective_mean_mag_profile == "ddf" ? "DDF" : "WFD")) sample vectors" *
            (mean_mag_profile == "" ? "" : "  (override: $mean_mag_profile)"))
end
if redshifted_mode
    println("  Redshift:     observer-frame toy dilation, z ~ truncated exp(rate=$(redshift_rate), z_max=$(redshift_max))")
    println("  AD redshift:  " * (true_ad_redshift_mode ? "generated physically inside ADtransfer" : "post-generation stretch approximation"))
    println("  Lag balance:  " * (observer_balance_mode ? "observer-frame targets in [$tau_min, $tau_max] d" : "rest-frame targets in [$tau_min, $tau_max] d"))
end
println("  Driving:      " * (mixed_driving_mode ? "realistic 50/50 DRW + broken power law" : "DRW only"))
println("  Var scale:    $(round(display_variability_scale, digits=3)) ($variability_scale_source)")
println("  Var target:   empirical $(uppercase(cadence_profile == "ddf" ? "DDF" : "WFD")) sigma_excess medians")
println("  BLR contam:   $(round(Int, blr_fraction * 100))% of samples")
println("  Latent sim:   $(latent_steps_per_day)x per day before Rubin sampling")
println("  Simple neg-lag frac: $(round(Int, simple_neg_lag_fraction * 100))%")
println("  Simple chromatic jitter σ: $(simple_chromatic_jitter_sigma)")
println("  Chromatic amp β range: [$amp_beta_min, $amp_beta_max]  " *
        "(mean $(round((amp_beta_min+amp_beta_max)/2, digits=3)) ⇒ toy y/u ≈ " *
        "$(round(2.645^((amp_beta_min+amp_beta_max)/2), digits=3)); " *
        "AD physics ≈ 0.89, challenge target ≈ 0.83)")
if dense_obs_frac > 0
    println("  Dense obs:    $(round(Int, dense_obs_frac * 100))% of samples, target mask coverage up to $(round(Int, dense_obs_target_max * 100))%")
end
println("  Output:       $output_path")
println()

# ── TF grid (0.1-day resolution, matching real data) ─────────────────────────
const τ_max = 120.0   # days
const τ_res = 0.1
τ_tf = collect(0.0 : τ_res : τ_max)
n_τ  = length(τ_tf)

# ── Real Rubin pipeline helpers ──────────────────────────────────────────────
function compute_sed_offsets(λ_array::Vector{Float64})
    λ_u = λ_array[1]
    return [(2.5 / 3.0) * log10(λ / λ_u) for λ in λ_array]
end

function sample_source_brightness(reprocessed_mag::Matrix{Float64},
                                  sed_offsets::Vector{Float64};
                                  rng::AbstractRNG,
                                  sat_limit::Float64=SAT_LIMIT,
                                  faint_limit::Float64=FAINT_LIMIT,
                                  median_m5::Union{Nothing, Dict{String, Float64}}=nothing)
    u_fluc_min = minimum(reprocessed_mag[:, 1])
    lo = sat_limit - u_fluc_min

    if !isnothing(median_m5)
        hi = Inf
        for (bi, band) in enumerate(BAND_NAMES)
            fluc_max = maximum(reprocessed_mag[:, bi])
            eff_faint = min(faint_limit, median_m5[band] - 1.0)
            hi_band = eff_faint - fluc_max - sed_offsets[bi]
            hi = min(hi, hi_band)
        end
    else
        y_fluc_max = maximum(reprocessed_mag[:, end])
        hi = faint_limit - y_fluc_max - sed_offsets[end]
    end

    if hi - lo < 0.5
        @warn "Narrow brightness feasibility window: lo=$(round(lo, digits=2)), hi=$(round(hi, digits=2)). Using midpoint."
        return (lo + hi) / 2.0
    end

    return lo + rand(rng) * (hi - lo)
end

function _ensure_on_syspath(dir::AbstractString)
    sys = pyimport("sys"); d = abspath(dir)
    pyconvert(Bool, sys.path.__contains__(d)) || sys.path.insert(0, d)
    return nothing
end

"""
    load_real_lsst_module() -> Py

Import `src/ad/lsst_pipeline.py` and return the module as a `Py`.
"""
function load_real_lsst_module()
    _ensure_on_syspath(CHALLENGE_DIR)

    py_lsst = pyimport("lsst_pipeline")
    expected = joinpath(CHALLENGE_DIR, "lsst_pipeline.py")
    got = pyconvert(String, py_lsst.__file__)
    realpath(got) == realpath(expected) || error(
        "lsst_pipeline resolved to $got, expected $expected — sys.path shadowing")
    return py_lsst
end

function resolve_cadence_path(profile::String)
    profile in ("parquet", "wfd") && return CADENCE_PATH
    profile == "ddf" && return DDF_CADENCE_PATH
    error("Unknown cadence_profile: $profile")
end

function resolve_mean_mag_template_dir(profile::String)
    profile == "ddf" && return DDF_TEMPLATE_DIR
    profile in ("parquet", "wfd") && return WFD_TEMPLATE_DIR
    error("Unknown cadence_profile: $profile")
end

function cadence_override_env(profile::String)
    return profile == "ddf" ? "DCNN2_DDF_CADENCE_PATH" : "DCNN2_WFD_CADENCE_PATH"
end

function mean_mag_override_env(profile::String)
    return profile == "ddf" ? "DCNN2_DDF_TEMPLATE_DIR" : "DCNN2_WFD_TEMPLATE_DIR"
end

function resolve_variability_targets(profile::String)
    haskey(PROFILE_SIGMA_EXCESS_TARGETS, profile) || error("Unknown cadence_profile: $profile")
    return PROFILE_SIGMA_EXCESS_TARGETS[profile]
end

function resolve_variability_scale(profile::String, requested_scale::Float64)
    if !isnan(requested_scale)
        return requested_scale
    end
    haskey(PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES, profile) || error("Unknown cadence_profile: $profile")
    return PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES[profile]
end

function preload_cadence(py_lsst, cadence_path::String)
    py_lsst.load_cadence(cadence_path)
    println("  Loaded LSST cadence: $cadence_path")
    return py_lsst
end

function get_loc_mask_coverages(py_lsst,
                                cadence_path::String,
                                loc_idxs::Vector{Int};
                                total_days::Float64=t_max_days,
                                mask_radius::Float64=0.5,
                                grid_step::Float64=1.0)
    py_result = py_lsst.get_loc_mask_coverages(
        cadence_path, pylist(loc_idxs), total_days, mask_radius, grid_step
    )
    return pyconvert(Vector{Float64}, py_result)
end

function build_dense_cadence_spec(py_lsst;
                                  cadence_path::String,
                                  base_loc_idx::Int,
                                  donor_loc_idxs::Vector{Int},
                                  target_coverage::Float64,
                                  total_days::Float64=t_max_days,
                                  mask_radius::Float64=0.5,
                                  seed::Int)
    # Returns the raw `Py` spec on purpose — see conversion policy at top of file.
    return py_lsst.build_dense_lsst_cadence(
        cadence_path, base_loc_idx, pylist(donor_loc_idxs), target_coverage, total_days, mask_radius, seed
    )
end

function scale_driving_params(params, scale::Float64)
    abs(scale - 1.0) < 1e-12 && return params
    out = params
    if hasproperty(out, :std_mag)
        out = merge(out, (; std_mag = out.std_mag * scale))
    end
    if hasproperty(out, :SF_inf)
        out = merge(out, (; SF_inf = out.SF_inf * scale))
    end
    return out
end

function apply_real_rubin_pipeline(py_lsst,
                                   times::Vector{Float64},
                                   reprocessed_mag::Matrix{Float64},
                                   mean_mags::Dict{String, Float64};
                                   cadence_path::String,
                                   loc_idx::Union{Int,Nothing}=nothing,
                                   cadence_spec=nothing,
                                   noise_seed::Int,
                                   rubin_m0::Float64=mean_mags["u"])
    py_result = if !isnothing(cadence_spec)
        py_lsst.apply_lsst_pipeline_from_spec(
            times, reprocessed_mag, pydict(mean_mags), cadence_spec, noise_seed
        )
    else
        @assert !isnothing(loc_idx)
        py_lsst.apply_lsst_pipeline(
            times, reprocessed_mag, pydict(mean_mags), cadence_path, loc_idx, noise_seed
        )
    end

    stored_loc_idx = isnothing(cadence_spec) ? loc_idx : pyconvert(Int, cadence_spec["base_loc_idx"])

    obs = Dict{String, Any}(
        "rubin_m0" => rubin_m0,
        "rubin_loc_idx" => stored_loc_idx,
        "rubin_mean_mags" => Float64[mean_mags[band] for band in BAND_NAMES],
    )

    for band in BAND_NAMES
        band_result = py_result[band]
        prefix = "rubin_$(band)"
        obs["$(prefix)_t"] = pyconvert(Vector{Float64}, band_result["t"])
        obs["$(prefix)_mag"] = pyconvert(Vector{Float64}, band_result["mag"])
        obs["$(prefix)_mag_clean"] = pyconvert(Vector{Float64}, band_result["mag_clean"])
        obs["$(prefix)_err"] = pyconvert(Vector{Float64}, band_result["err"])
        obs["$(prefix)_m5"] = pyconvert(Vector{Float64}, band_result["m5"])
        obs["$(prefix)_n_obs"] = pyconvert(Int, band_result["n_obs"])
        obs["$(prefix)_n_sat"] = pyconvert(Int, band_result["n_sat"])
        obs["$(prefix)_n_faint"] = pyconvert(Int, band_result["n_faint"])
    end

    return obs
end

function get_valid_template_ids(py_lsst, template_dir::String)
    return pyconvert(Vector{String}, py_lsst.get_valid_template_ids(template_dir))
end

function get_template_mean_mags(py_lsst, template_dir::String; template_id::String)
    py_result = py_lsst.get_template_mean_mags(template_dir, template_id)
    return Dict{String, Float64}(band => pyconvert(Float64, py_result[band]) for band in BAND_NAMES)
end

function load_profile_mean_mag_catalog(py_lsst, template_dir::String)
    ids = get_valid_template_ids(py_lsst, template_dir)
    catalog_ids = String[]
    catalog_vectors = Vector{Vector{Float64}}()

    for template_id in ids
        mean_mag_dict = get_template_mean_mags(py_lsst, template_dir; template_id=template_id)
        mean_mag_vec = Float64[mean_mag_dict[band] for band in BAND_NAMES]
        if all(isfinite, mean_mag_vec)
            push!(catalog_ids, template_id)
            push!(catalog_vectors, mean_mag_vec)
        end
    end

    isempty(catalog_vectors) && error("No finite mean-mag templates found in $template_dir")
    return (ids=catalog_ids, mean_mags=catalog_vectors)
end

function apply_template_rubin_pipeline(py_lsst,
                                       times::Vector{Float64},
                                       reprocessed_mag::Matrix{Float64},
                                       mean_mags::Dict{String, Float64},
                                       template_dir::String;
                                       template_id::String,
                                       noise_seed::Int)
    py_result = py_lsst.apply_template_pipeline(
        times, reprocessed_mag, pydict(mean_mags), template_dir, template_id, noise_seed
    )

    obs = Dict{String, Any}(
        "rubin_m0" => mean_mags["u"],
        "rubin_loc_idx" => -1,
        "rubin_template_id" => template_id,
        "rubin_mean_mags" => Float64[mean_mags[band] for band in BAND_NAMES],
    )

    for band in BAND_NAMES
        band_result = py_result[band]
        prefix = "rubin_$(band)"
        obs["$(prefix)_t"] = pyconvert(Vector{Float64}, band_result["t"])
        obs["$(prefix)_mag"] = pyconvert(Vector{Float64}, band_result["mag"])
        obs["$(prefix)_mag_clean"] = pyconvert(Vector{Float64}, band_result["mag_clean"])
        obs["$(prefix)_err"] = pyconvert(Vector{Float64}, band_result["err"])
        obs["$(prefix)_m5"] = pyconvert(Vector{Float64}, band_result["m5"])
        obs["$(prefix)_n_obs"] = pyconvert(Int, band_result["n_obs"])
        obs["$(prefix)_n_sat"] = pyconvert(Int, band_result["n_sat"])
        obs["$(prefix)_n_faint"] = pyconvert(Int, band_result["n_faint"])
    end

    return obs
end

function sample_cadence_fluctuations(py_lsst,
                                     times::Vector{Float64},
                                     reprocessed_mag::Matrix{Float64};
                                     cadence_path::String,
                                     loc_idx::Union{Int,Nothing}=nothing,
                                     cadence_spec=nothing)
    py_result = if !isnothing(cadence_spec)
        py_lsst.sample_lsst_cadence_from_spec(times, reprocessed_mag, cadence_spec)
    else
        @assert !isnothing(loc_idx)
        py_lsst.sample_lsst_cadence(times, reprocessed_mag, cadence_path, loc_idx)
    end
    sampled = Dict{String, Dict{String, Any}}()
    for band in BAND_NAMES
        band_result = py_result[band]
        sampled[band] = Dict(
            "t" => pyconvert(Vector{Float64}, band_result["t"]),
            "mag_fluc" => pyconvert(Vector{Float64}, band_result["mag_fluc"]),
            "m5" => pyconvert(Vector{Float64}, band_result["m5"]),
            "n_visits" => pyconvert(Int, band_result["n_visits"]),
        )
    end
    return sampled
end

function sample_source_brightness_at_cadence(cadence_sampled::Dict{String, Dict{String, Any}},
                                             sed_offsets::Vector{Float64};
                                             rng::AbstractRNG,
                                             sat_limit::Float64=SAT_LIMIT,
                                             faint_limit::Float64=FAINT_LIMIT)
    u_sample = cadence_sampled["u"]["mag_fluc"]
    u_fluc_min = isempty(u_sample) ? 0.0 : minimum(u_sample)
    lo = sat_limit - u_fluc_min

    hi = Inf
    for (bi, band) in enumerate(BAND_NAMES)
        fluc = cadence_sampled[band]["mag_fluc"]
        m5_vals = cadence_sampled[band]["m5"]
        isempty(fluc) && continue

        fluc_max = maximum(fluc)
        eff_faint = isempty(m5_vals) ? faint_limit : min(faint_limit, median(m5_vals) - 1.0)
        hi_band = eff_faint - fluc_max - sed_offsets[bi]
        hi = min(hi, hi_band)
    end

    if !isfinite(hi)
        hi = faint_limit - sed_offsets[end]
    end

    if hi - lo < 0.5
        @warn "Narrow cadence-sampled brightness window: lo=$(round(lo, digits=2)), hi=$(round(hi, digits=2)). Using midpoint."
        return (lo + hi) / 2.0
    end

    return lo + rand(rng) * (hi - lo)
end

function compute_profile_shift_window(base_mean_mags::Vector{Float64},
                                      cadence_sampled::Dict{String, Dict{String, Any}};
                                      sat_limit::Float64=SAT_LIMIT,
                                      faint_limit::Float64=FAINT_LIMIT)
    lo = -Inf
    hi = Inf

    for (bi, band) in enumerate(BAND_NAMES)
        sampled = cadence_sampled[band]
        fluc = sampled["mag_fluc"]
        isempty(fluc) && continue

        fluc_min = minimum(fluc)
        fluc_max = maximum(fluc)
        m5_vals = sampled["m5"]
        eff_faint = isempty(m5_vals) ? faint_limit : min(faint_limit, median(m5_vals) - 1.0)

        lo = max(lo, sat_limit - (base_mean_mags[bi] + fluc_min))
        hi = min(hi, eff_faint - (base_mean_mags[bi] + fluc_max))
    end

    if !isfinite(lo)
        lo = 0.0
    end
    if !isfinite(hi)
        hi = 0.0
    end

    return lo, hi
end

function make_profile_mean_mag_sample(catalog, idx::Int,
                                      cadence_sampled::Dict{String, Dict{String, Any}})
    base_vec = catalog.mean_mags[idx]
    lo, hi = compute_profile_shift_window(base_vec, cadence_sampled)
    if lo <= hi
        shift = clamp(0.0, lo, hi)
        return (
            template_id=catalog.ids[idx],
            feasible=true,
            shift=shift,
            mean_mags=base_vec .+ shift,
        )
    end

    shift = (lo + hi) / 2.0
    return (
        template_id=catalog.ids[idx],
        feasible=false,
        shift=shift,
        mean_mags=base_vec .+ shift,
    )
end

function sample_profile_mean_mags(catalog,
                                  cadence_sampled::Dict{String, Dict{String, Any}};
                                  rng::AbstractRNG,
                                  preferred_idx::Union{Nothing,Int}=nothing,
                                  max_tries::Int=256)
    if !isnothing(preferred_idx)
        @assert 1 <= preferred_idx <= length(catalog.ids)
        preferred = make_profile_mean_mag_sample(catalog, preferred_idx, cadence_sampled)
        preferred.feasible && return preferred
    end

    best_idx = 1
    best_lo = 0.0
    best_hi = -Inf
    best_gap = Inf

    for _ in 1:max_tries
        idx = rand(rng, eachindex(catalog.mean_mags))
        sample = make_profile_mean_mag_sample(catalog, idx, cadence_sampled)
        sample.feasible && return sample

        lo, hi = compute_profile_shift_window(catalog.mean_mags[idx], cadence_sampled)
        gap = lo - hi
        if gap < best_gap
            best_gap = gap
            best_idx = idx
            best_lo = lo
            best_hi = hi
        end
    end

    shift = (best_lo + best_hi) / 2.0
    return (
        template_id=catalog.ids[best_idx],
        feasible=false,
        shift=shift,
        mean_mags=catalog.mean_mags[best_idx] .+ shift,
    )
end

function scale_cadence_sampled!(cadence_sampled::Dict{String, Dict{String, Any}},
                                scale::Float64)
    abs(scale - 1.0) < 1e-12 && return cadence_sampled
    for band in BAND_NAMES
        sampled = cadence_sampled[band]
        sampled["mag_fluc"] .*= scale
    end
    return cadence_sampled
end

function sample_exponential_redshift(; rate::Float64=redshift_rate,
                                       z_max::Float64=redshift_max,
                                       rng::AbstractRNG=Random.GLOBAL_RNG)
    u = rand(rng)
    z = -log(1.0 - u * (1.0 - exp(-rate * z_max))) / rate
    return clamp(z, 0.0, z_max)
end

function sample_realistic_driving_params(log_mass::Float64; rng::AbstractRNG=Random.GLOBAL_RNG)
    M_BH = 10.0^log_mass
    M_i = estimate_Mi_from_MBH(M_BH)

    if rand(rng) < 0.5
        tau_rest = macleod2010_tau(M_BH, M_i, 4000.0)
        SF_inf = macleod2010_SF_inf(M_BH, M_i, 4000.0)
        tau_rest *= 10.0^(0.2 * randn(rng))
        SF_inf *= 10.0^(0.15 * randn(rng))
        tau_rest = clamp(tau_rest, 10.0, 2000.0)
        SF_inf = clamp(SF_inf, 0.03, 0.6)
        std_mag = SF_inf / sqrt(2.0)
        return (psd_type="drw", std_mag=std_mag, tau_rest=tau_rest, SF_inf=SF_inf)
    end

    _, log_nu_b_rest, _ = break_frequency_from_mass(log_mass; M_i=M_i)
    log_nu_b_rest += 0.2 * randn(rng)
    log_nu_b_rest = clamp(log_nu_b_rest, -4.0, -1.5)
    alpha_L = 1.0
    alpha_H = 2.0 + rand(rng)
    std_mag = 0.05 + rand(rng) * 0.25
    return (psd_type="broken_powerlaw", std_mag=std_mag,
            alpha_L=alpha_L, alpha_H=alpha_H, log_nu_b_rest=log_nu_b_rest)
end

function generate_mixed_driving(rng; log_mass::Float64=8.0, z::Float64=0.0,
                                npoints::Int=nT, dt_days::Float64=1.0)
    params = sample_realistic_driving_params(log_mass; rng=rng)
    stretch = 1.0 + z

    if params.psd_type == "drw"
        tau_obs = params.tau_rest * stretch
        _, lc = generate_drw_lightcurve(
            npoints, dt_days, tau_obs;
            mean_mag=0.0, std_mag=params.std_mag, extra_time_factor=2, rng=rng
        )
        lc .-= mean(lc)
        return Float64.(lc), merge(params, (tau=tau_obs,))
    end

    log_nu_b_obs = params.log_nu_b_rest - log10(stretch)
    nu_b_obs = 10.0^log_nu_b_obs
    _, lc = generate_broken_powerlaw_lightcurve(
        npoints, dt_days, params.alpha_L, params.alpha_H, nu_b_obs;
        mean_mag=0.0, std_mag=params.std_mag, extra_time_factor=2, rng=rng
    )
    lc .-= mean(lc)
    return Float64.(lc), merge(params, (log_nu_b=log_nu_b_obs,))
end

function stretch_tf_observer_frame(Ψ_rest::Matrix{Float64},
                                   τ_grid::Vector{Float64},
                                   stretch::Float64)
    abs(stretch - 1.0) < 1e-10 && return copy(Ψ_rest)

    dt = τ_grid[2] - τ_grid[1]
    nτ = length(τ_grid)
    Ψ_obs = zeros(size(Ψ_rest))

    for b in 1:size(Ψ_rest, 2)
        for i in 1:nτ
            τ_in = τ_grid[i] / stretch
            if τ_in < τ_grid[1] || τ_in > τ_grid[end]
                continue
            end

            pos = (τ_in - τ_grid[1]) / dt + 1.0
            j0 = clamp(floor(Int, pos), 1, nτ)
            j1 = clamp(j0 + 1, 1, nτ)
            frac = clamp(pos - j0, 0.0, 1.0)
            y0 = Ψ_rest[j0, b]
            y1 = Ψ_rest[j1, b]
            Ψ_obs[i, b] = ((1.0 - frac) * y0 + frac * y1) / stretch
        end
    end

    # The 1/stretch factor conserves each band's integral, so inter-band ratios
    # survive the stretch; a single u-band re-anchor fixes any edge-clipping
    # drift without erasing the ratios.
    normalize_tf_reference_band!(Ψ_obs)

    return Ψ_obs
end

# ── CNN-target normalization ─────────────────────────────────────────────────
# Targets and forward responses are reference-band (u, column 1) normalized:
# one scalar for the whole matrix, so inter-band amplitude ratios are preserved.
# Independent per-band normalization is forbidden because it removes the area
# ratios from the synthetic light curves. See FIX_AMPLITUDE_PLAN.md.
function normalize_tf_reference_band!(Ψ::AbstractMatrix)
    ref = sum(@view Ψ[:, 1])
    if ref > 1e-12 && isfinite(ref)
        Ψ ./= ref
    end
    return Ψ
end

# Ratio-preserving observed (AD+BLR) target from the per-band kernel returned
# by BLR_contaminate: band b's total amplitude is T_b = A_b / (1 - f_b) with
# A_b the reference-band-normalized AD amplitude (A_u = 1) and f_b the BLR
# fraction of the variable response. Result is re-anchored to the u band.
function contaminated_target_from_kernel(Ψ_kernel::AbstractMatrix,
                                          Ψ_AD::AbstractMatrix,
                                          blr_fractions::AbstractVector)
    A = vec(sum(Ψ_AD, dims=1))
    T = A ./ max.(1.0 .- blr_fractions, 0.05)   # guard f_b → 1
    Ψ_target = Ψ_kernel .* T'
    return normalize_tf_reference_band!(Ψ_target)
end

function simple_chromatic_scale_factors(n_λ::Int;
                                        λ_array::Union{Vector{Float64},Nothing}=nothing,
                                        rng::AbstractRNG=Random.GLOBAL_RNG,
                                        jitter_sigma::Float64=simple_chromatic_jitter_sigma)
    if isnothing(λ_array) || length(λ_array) != n_λ
        return ones(Float64, n_λ)
    end

    λ_ref_local = λ_array[1]
    scales = [
        (λ / λ_ref_local)^(4.0 / 3.0) * exp(jitter_sigma * randn(rng))
        for λ in λ_array
    ]
    scales[1] = 1.0
    clamp!(scales, 0.3, 6.0)

    for b in 2:n_λ
        if scales[b] < scales[b - 1]
            scales[b] = scales[b - 1]
        end
    end

    return scales
end

# Per-band AREA factors A_b = (λ_b/λ_u)^β, decoupled from the λ^(4/3) delay stretch
# computed by simple_chromatic_scale_factors. β is centred on the tilt that makes
# the AD + toy mixture match the data-challenge sample (β ≈ -0.26, y/u ≈ 0.78 for
# the toy half); measured AD behaviour is β ≈ -0.11 (y/u ≈ 0.89). Note the range
# used to run up to the legacy pure-4/3 value (y/u ≈ 3.7), which was the delay
# exponent misapplied to amplitude — see amp_beta_min/max above.
# Deliberately NO monotone-nondecreasing enforcement (unlike the delay factors
# above): real AD area ratios can decrease with λ (β < 0).
function simple_chromatic_amp_factors(n_λ::Int, β::Float64;
                                       λ_array::Union{Vector{Float64},Nothing}=nothing)
    (isnothing(λ_array) || length(λ_array) != n_λ) && return ones(Float64, n_λ)
    λ_ref_local = λ_array[1]
    A = [(λ / λ_ref_local)^β for λ in λ_array]
    A[1] = 1.0
    clamp!(A, 0.2, 6.0)
    return A
end

function sample_toy_simple_shape_params(shape_type::Symbol, τ_center::Float64, σ::Float64;
                                        neg_lag_fraction::Float64=simple_neg_lag_fraction,
                                        lag_scale::Float64=1.0,
                                        rng::AbstractRNG=Random.GLOBAL_RNG)
    has_neg_lag = rand(rng) < neg_lag_fraction

    if shape_type == :gaussian
        τ_center_base = has_neg_lag ? (-5.0 + rand(rng) * 4.5) * lag_scale : τ_center
        return (shape_params=(σ=σ, τ_center=τ_center_base),
                τ_center_meta=τ_center_base,
                has_neg_lag=has_neg_lag)
    elseif shape_type == :exponential
        τ_scale = σ
        τ_onset = has_neg_lag ? (-5.0 + rand(rng) * 4.5) * lag_scale : (τ_center - σ)
        return (shape_params=(τ_scale=τ_scale, τ_onset=τ_onset),
                τ_center_meta=τ_onset + τ_scale,
                has_neg_lag=has_neg_lag)
    else
        error("Unknown simple shape type: $shape_type")
    end
end

function simple_tf_effective_support(shape_type::Symbol,
                                     shape_params::NamedTuple,
                                     scale_factors::Vector{Float64})
    if shape_type == :exponential
        onsets = shape_params.τ_onset .* scale_factors
        scales = shape_params.τ_scale .* scale_factors
        return (minimum(onsets), maximum(onsets .+ 10.0 .* scales))
    elseif shape_type == :gaussian
        centers = shape_params.τ_center .* scale_factors
        widths = shape_params.σ .* scale_factors
        return (minimum(centers .- 5.0 .* widths), maximum(centers .+ 5.0 .* widths))
    else
        error("Unknown simple shape type: $shape_type")
    end
end

function generate_simple_tf(τ_grid::Vector{Float64}, shape_type::Symbol,
                            shape_params::NamedTuple, n_λ::Int;
                            scale_factors::Vector{Float64},
                            amp_factors::Vector{Float64}=ones(Float64, n_λ))
    Ψ = zeros(length(τ_grid), n_λ)
    for b in 1:n_λ
        s = scale_factors[b]
        if shape_type == :exponential
            τ_scale_b = shape_params.τ_scale * s
            τ_onset_b = shape_params.τ_onset * s
            for i in eachindex(τ_grid)
                dt = τ_grid[i] - τ_onset_b
                if dt >= 0.0 && τ_scale_b > 1e-10
                    Ψ[i, b] = exp(-dt / τ_scale_b)
                end
            end
        elseif shape_type == :gaussian
            σ_b = shape_params.σ * s
            τ_center_b = shape_params.τ_center * s
            for i in eachindex(τ_grid)
                Ψ[i, b] = exp(-0.5 * ((τ_grid[i] - τ_center_b) / σ_b)^2)
            end
        else
            error("Unknown simple shape type: $shape_type")
        end

        if sum(Ψ[:, b]) == 0.0
            Ψ[1, b] = 1.0
        end
    end

    # Decouple area from delay stretch: unit-peak stretched shapes have area
    # ∝ scale_factors[b] (gaussian: σ_b√(2π); exponential: τ_scale_b), so
    # multiplying by amp_factors[b]/scale_factors[b] makes area ∝ amp_factors[b]
    # exactly. amp_factors comes from simple_chromatic_amp_factors(β) — a
    # continuously-drawn area exponent, independent of the delay stretch.
    for b in 1:n_λ
        Ψ[:, b] .*= amp_factors[b] / scale_factors[b]
    end

    # Reference-band normalization anchors u to 1. Band-sum ratios now track
    # the independently-drawn amplitude exponent β, not the λ^(4/3) delay
    # stretch: measured real AD pool has y/u = 0.94±0.37 (β≈0), not the legacy
    # pure-4/3 value (β=4/3 ⇒ y/u≈3.7) — see simple_chromatic_amp_factors.
    normalize_tf_reference_band!(Ψ)

    return Ψ
end

function build_toy_simple_tf_setup(shape_type::Symbol, τ_center::Float64, σ::Float64;
                                   lag_scale::Float64=1.0,
                                   rng::AbstractRNG=Random.GLOBAL_RNG,
                                   amp_rng::AbstractRNG=Random.GLOBAL_RNG)
    shape_result = sample_toy_simple_shape_params(
        shape_type, τ_center, σ;
        neg_lag_fraction=simple_neg_lag_fraction,
        lag_scale=lag_scale,
        rng=rng)
    scale_factors = simple_chromatic_scale_factors(
        n_bands; λ_array=BAND_WAVELENGTHS, rng=rng,
        jitter_sigma=simple_chromatic_jitter_sigma)
    # β (chromatic AREA exponent) is drawn from amp_rng — a side RNG independent
    # of the main per-sample rng — so that varying amp_beta_min/max never shifts
    # the main random stream (neg-lag roll, driving lightcurve, cadence, etc.).
    amp_beta = amp_beta_min + rand(amp_rng) * (amp_beta_max - amp_beta_min)
    amp_factors = simple_chromatic_amp_factors(n_bands, amp_beta; λ_array=BAND_WAVELENGTHS)
    τ_lo, τ_hi = simple_tf_effective_support(shape_type, shape_result.shape_params, scale_factors)
    τ_start = min(0.0, τ_lo)
    τ_end = max(τ_max, τ_hi)
    τ_grid_local = collect(τ_start:τ_res:τ_end)
    if τ_grid_local[end] < τ_end - 0.5 * τ_res
        push!(τ_grid_local, τ_end)
    end

    Ψ = generate_simple_tf(τ_grid_local, shape_type, shape_result.shape_params, n_bands;
                           scale_factors=scale_factors, amp_factors=amp_factors)
    return (
        τ_tf=τ_grid_local,
        Ψ=Ψ,
        τ_center=shape_result.τ_center_meta,
        σ=σ,
        has_neg_lag=shape_result.has_neg_lag,
        scale_factors=scale_factors,
        amp_beta=amp_beta,
    )
end

# ── DRW driving lightcurve generator (Timmer & König FFT method) ─────────────
"""
Generate a DRW lightcurve at 1-day cadence over nT points.
Returns mean-subtracted magnitudes with variability ~ SF_inf.
"""
function generate_drw_driving(rng; τ_drw=200.0, SF_inf=0.2, npoints=nT, dt_days::Float64=1.0)
    # PSD: S(f) = τ / (1 + (2π f τ)^2)   [Lorentzian]
    freqs = FFTW.rfftfreq(npoints, 1.0 / dt_days)
    psd   = [f == 0 ? 0.0 : τ_drw / (1.0 + (2π * f * τ_drw)^2) for f in freqs]

    # Random phases
    amplitudes = sqrt.(psd) .* randn(rng, length(freqs)) .+
                 sqrt.(psd) .* randn(rng, length(freqs)) .* im
    amplitudes[1] = 0.0   # zero mean

    lc = irfft(amplitudes, npoints)

    # Scale to desired SF_inf
    lc .*= SF_inf / std(lc)
    lc .-= mean(lc)

    return Float64.(lc)
end

# ── Convolution: driving × TF → reprocessed per-band lightcurves ─────────────
"""
Convolve fractional driving-flux perturbations with the amplitude-bearing
per-band responses and add them to a unit steady baseline. The returned named
tuple includes centered magnitude fluctuations, the raw linear response, and
the positivity-limited shared response strength.
"""
function convolve_with_tf(driving_mag, Ψ, τ_grid;
                          dt_days::Float64=1.0,
                          kappa::Float64=1.0)
    return render_additive_response_from_mag(
        driving_mag, Ψ, τ_grid;
        dt_days=dt_days, kappa=kappa, min_flux=RESPONSE_MIN_FLUX)
end

# ── Rubin-like observation cadence generator ─────────────────────────────────
# Approximate LSST 10-year visit counts per band (WFD baseline v3.0)
const RUBIN_VISITS_PER_BAND = [56, 80, 184, 184, 160, 160]  # u g r i z y

"""
Generate Rubin-like observation times for one sample.
Returns a vector of observation day indices per band.
Simulates: ~6-month observing seasons with ~6-month gaps, random visit spacing within seasons.
"""
function generate_rubin_cadence(rng, t_grid; n_visits_per_band=RUBIN_VISITS_PER_BAND)
    t_max = t_grid[end]
    n_years = t_max / 365.25

    # Define observing seasons: ~180 days on, ~185 days off per year
    # Season start shifts slightly each year (field accessibility varies)
    season_starts = Float64[]
    season_ends   = Float64[]
    for yr in 0:ceil(Int, n_years)-1
        s_start = yr * 365.25 + 60.0 + randn(rng) * 10   # ~March start
        s_end   = s_start + 170.0 + randn(rng) * 15       # ~6-month season
        s_start = max(s_start, 0.0)
        s_end   = min(s_end, t_max)
        if s_end > s_start + 30   # at least 30 days
            push!(season_starts, s_start)
            push!(season_ends, s_end)
        end
    end

    obs_per_band = Vector{Vector{Int}}(undef, length(n_visits_per_band))

    for (b, n_vis) in enumerate(n_visits_per_band)
        # Distribute visits across seasons proportional to season length
        total_season_days = sum(season_ends .- season_starts)
        obs_days = Float64[]

        for (ss, se) in zip(season_starts, season_ends)
            season_len = se - ss
            n_this_season = round(Int, n_vis * season_len / total_season_days)
            n_this_season = max(n_this_season, 1)

            # Random visits within the season, with minimum ~2-day spacing
            visits = sort(ss .+ rand(rng, n_this_season) .* season_len)

            # Enforce minimum spacing of ~1 day
            filtered = [visits[1]]
            for v in visits[2:end]
                if v - filtered[end] >= 1.0
                    push!(filtered, v)
                end
            end
            append!(obs_days, filtered)
        end

        # Convert to nearest grid indices
        obs_idx = unique(sort([argmin(abs.(t_grid .- d)) for d in obs_days]))
        obs_per_band[b] = obs_idx
    end

    return obs_per_band
end

# ── Pre-generate AD transfer function pool / enable BLR helpers ─────────────
ad_pool = nothing  # will be Vector{NamedTuple} if ad_frac > 0
ad_balance_info = nothing
need_adtransfer = ad_frac > 0 || blr_fraction > 0

if need_adtransfer
    include(AD_MODULE_PATH)
    using .ADtransfer

    function copy_ad_params_with_redshift(params::ADtransfer.AccretionDiskParams,
                                          redshift::Float64)
        return ADtransfer.AccretionDiskParams(
            log_mass = params.log_mass,
            spin = params.spin,
            inclination = params.inclination,
            log_eddington_ratio = params.log_eddington_ratio,
            height = params.height,
            redshift = redshift,
            f_lamp = params.f_lamp,
            beta = params.beta
        )
    end

    function make_aux_ad_params(log_mass::Float64, redshift::Float64; rng::AbstractRNG=Random.GLOBAL_RNG)
        return ADtransfer.AccretionDiskParams(
            log_mass = log_mass,
            spin = -0.99 + rand(rng) * 1.98,
            inclination = 5.0 + rand(rng) * 80.0,
            log_eddington_ratio = -2.0 + rand(rng) * 2.0,
            height = 2.0 + rand(rng) * 48.0,
            redshift = redshift,
            f_lamp = 0.001 + rand(rng) * 0.099,
            beta = 0.5 + rand(rng) * 0.5
        )
    end

    # Gaussian smoothing for AD TF histogram noise
    function smooth_tf!(Ψ, σ_bins, nb)
        σ_bins <= 0 && return
        n = size(Ψ, 1)
        kernel_half = ceil(Int, 3 * σ_bins)
        kernel = [exp(-0.5 * (i / σ_bins)^2) for i in -kernel_half:kernel_half]
        kernel ./= sum(kernel)
        buf = zeros(n)
        for b in 1:nb
            for i in 1:n
                s = 0.0
                for (ki, k) in enumerate(-kernel_half:kernel_half)
                    j = clamp(i + k, 1, n)
                    s += Ψ[j, b] * kernel[ki]
                end
                buf[i] = s
            end
            Ψ[:, b] .= buf
        end
    end

    function build_ad_pool(n_needed, rng_seed, lm_min, lm_max, wavelengths,
                           τ_grid_max, τ_grid_res, nsrc, nb, nτ_local, τ_min_local, τ_max_local,
                           smooth_σ_days; use_true_redshift::Bool=false,
                           balance_observer_frame::Bool=false,
                           redshift_rate_local::Float64=redshift_rate,
                           redshift_max_local::Float64=redshift_max)
        pool = Vector{NamedTuple{(:Ψ, :τ_center, :τ_center_obs, :τ_center_balance, :z, :params),
            Tuple{Matrix{Float64}, Float64, Float64, Float64, Float64, ADtransfer.AccretionDiskParams}}}()
        ad_rng = MersenneTwister(rng_seed)
        attempts = 0
        smooth_σ_bins = smooth_σ_days / τ_grid_res  # convert days to bins

        while length(pool) < n_needed && attempts < n_needed * 5
            attempts += 1

            lm  = lm_min + rand(ad_rng) * (lm_max - lm_min)
            sp  = -0.99 + rand(ad_rng) * 1.98
            inc = 5.0 + rand(ad_rng) * 80.0
            ler = -2.0 + rand(ad_rng) * 2.0
            ht  = 2.0 + rand(ad_rng) * 48.0
            fl  = 0.001 + rand(ad_rng) * 0.099
            bt  = 0.5 + rand(ad_rng) * 0.5
            z_pool = use_true_redshift ? sample_exponential_redshift(
                ; rate=redshift_rate_local, z_max=redshift_max_local, rng=ad_rng) : 0.0

            params = ADtransfer.AccretionDiskParams(
                log_mass=lm, spin=sp, inclination=inc,
                log_eddington_ratio=ler, height=ht,
                redshift=z_pool, f_lamp=fl, beta=bt
            )

            try
                τ_ad, Ψ_ad = ADtransfer.generate_transfer_function(
                    params, Float64.(wavelengths);
                    kernel_num_days=τ_grid_max, kernel_resolution=τ_grid_res,
                    Nsrc=nsrc, GR=true
                )

                # Smooth to remove histogram shot noise
                smooth_tf!(Ψ_ad, smooth_σ_bins, nb)

                # Reference-band re-anchor (generate_transfer_function already
                # returns u-normalized Ψ; smoothing can drift the scale).
                # Per-band normalization is forbidden — it erases amplitude ratios.
                normalize_tf_reference_band!(Ψ_ad)

                # Compute u-band mean delay (u band sums to 1 after re-anchor)
                τ_u_obs = sum(τ_ad .* Ψ_ad[:, 1])
                τ_u_rest = τ_u_obs / (1.0 + z_pool)

                τ_balance = balance_observer_frame ? τ_u_obs : τ_u_rest

                # Accept only if the selected balance target falls in range
                if τ_min_local <= τ_balance <= τ_max_local
                    if length(τ_ad) == nτ_local
                        push!(pool, (Ψ=Ψ_ad, τ_center=τ_u_rest, τ_center_obs=τ_u_obs,
                                     τ_center_balance=τ_balance, z=z_pool, params=params))
                    else
                        Ψ_resampled = zeros(nτ_local, nb)
                        n_copy = min(length(τ_ad), nτ_local)
                        Ψ_resampled[1:n_copy, :] = Ψ_ad[1:n_copy, :]
                        normalize_tf_reference_band!(Ψ_resampled)
                        push!(pool, (Ψ=Ψ_resampled, τ_center=τ_u_rest, τ_center_obs=τ_u_obs,
                                     τ_center_balance=τ_balance, z=z_pool, params=params))
                    end
                end
            catch
            end

            if length(pool) % 100 == 0 && length(pool) > 0
                println("  AD pool: $(length(pool)) / $n_needed  ($attempts attempts, $(round(100*length(pool)/attempts, digits=0))% acceptance)")
            end
        end

        println("  AD pool ready: $(length(pool)) TFs from $attempts attempts ($(round(100*length(pool)/attempts, digits=0))% acceptance)")
        return pool
    end

    function build_ad_balance_info(ad_pool, τ_min_local, τ_max_local, n_bins;
                                   observer_frame::Bool=false)
        n_bins = max(1, n_bins)
        edges = collect(range(τ_min_local, τ_max_local, length=n_bins + 1))
        bin_members = [Int[] for _ in 1:n_bins]

        for (i, entry) in enumerate(ad_pool)
            τ_value = observer_frame ? entry.τ_center_obs : entry.τ_center
            bin_idx = clamp(searchsortedlast(edges, τ_value), 1, n_bins)
            push!(bin_members[bin_idx], i)
        end

        counts = [length(bin) for bin in bin_members]
        centers = [(edges[i] + edges[i+1]) / 2 for i in 1:n_bins]

        println("  AD τ-balance bins:")
        for i in 1:n_bins
            println("    $(round(centers[i], digits=2)) d -> $(counts[i]) pool entries")
        end
        if any(==(0), counts)
            @warn "Some AD delay bins are empty; balanced sampling will fall back to the nearest populated bin."
        end

        return (edges=edges, bins=bin_members)
    end

    function sample_balanced_ad_entry(rng, ad_pool, balance_info, τ_target)
        isempty(ad_pool) && error("AD pool is empty; cannot sample balanced AD transfer functions.")

        edges = balance_info.edges
        bins = balance_info.bins
        n_bins = length(bins)
        target_bin = clamp(searchsortedlast(edges, τ_target), 1, n_bins)

        if !isempty(bins[target_bin])
            return ad_pool[rand(rng, bins[target_bin])]
        end

        for radius in 1:n_bins
            candidate_indices = Int[]
            left = target_bin - radius
            right = target_bin + radius

            if left >= 1 && !isempty(bins[left])
                append!(candidate_indices, bins[left])
            end
            if right <= n_bins && !isempty(bins[right])
                append!(candidate_indices, bins[right])
            end
            if !isempty(candidate_indices)
                return ad_pool[rand(rng, candidate_indices)]
            end
        end

        return ad_pool[rand(rng, 1:length(ad_pool))]
    end

    if ad_frac > 0
        n_ad_needed = ceil(Int, n_samples * ad_frac * 1.1)
        println("Pre-generating AD transfer function pool (need ≥ $(ceil(Int, n_samples * ad_frac)), Nsrc=$ad_nsrc, smooth σ=$(ad_smooth_σ)d)...")
        ad_pool = build_ad_pool(n_ad_needed, seed + 1000, ad_log_mass_min, ad_log_mass_max,
                                BAND_WAVELENGTHS, τ_max, τ_res, ad_nsrc, n_bands, n_τ, tau_min, tau_max,
                                ad_smooth_σ; use_true_redshift=true_ad_redshift_mode,
                                balance_observer_frame=observer_balance_mode,
                                redshift_rate_local=redshift_rate, redshift_max_local=redshift_max)

        if length(ad_pool) < ceil(Int, n_samples * ad_frac)
            @warn "AD pool smaller than needed! Got $(length(ad_pool)), need $(ceil(Int, n_samples * ad_frac)). Will resample with replacement."
        end

        if ad_balance
            ad_balance_info = build_ad_balance_info(ad_pool, tau_min, tau_max, ad_balance_bins;
                                                    observer_frame=observer_balance_mode)
        end
    end
end

# ── Generate all samples ─────────────────────────────────────────────────────
rng = MersenneTwister(seed)
n_blr = ceil(Int, n_samples * blr_fraction)
n_ad_only = n_samples - n_blr
blr_flags = vcat(fill(true, n_blr), fill(false, n_ad_only))
shuffle!(MersenneTwister(seed + 17), blr_flags)
sim_steps_per_day = rubin_pipeline_mode ? latent_steps_per_day : 1
sim_dt_days = 1.0 / sim_steps_per_day
sim_nT = Int(round(t_max_days * sim_steps_per_day)) + 1
sim_t_grid = collect(range(0.0, step=sim_dt_days, length=sim_nT))

# 1-day time grid (same as loadRubinData)
t_grid = collect(range(0.0, t_max_days, length=nT))
sed_offsets = compute_sed_offsets(BAND_WAVELENGTHS)
py_lsst = nothing
valid_loc_idxs = Int[]
valid_loc_coverages = Dict{Int, Float64}()
cadence_path = resolve_cadence_path(cadence_profile)
mean_mag_template_dir = resolve_mean_mag_template_dir(effective_mean_mag_profile)
profile_mean_mag_catalog = nothing
effective_variability_scale = resolve_variability_scale(cadence_profile, variability_scale)
variability_targets = resolve_variability_targets(cadence_profile)

if rubin_pipeline_mode
    println("Initializing real Rubin observation pipeline...")
    cadence_env = cadence_override_env(cadence_profile)
    isfile(cadence_path) || error("Cadence parquet not found: $cadence_path (override with ENV[\"$cadence_env\"])")
    py_lsst = preload_cadence(load_real_lsst_module(), cadence_path)
    valid_loc_idxs = pyconvert(Vector{Int}, py_lsst.get_valid_loc_idxs(cadence_path))
    println("  Valid loc_idx count: $(length(valid_loc_idxs))")
    if dense_obs_frac > 0
        coverage_vals = get_loc_mask_coverages(py_lsst, cadence_path, valid_loc_idxs;
                                               total_days=t_max_days, mask_radius=0.5, grid_step=1.0)
        valid_loc_coverages = Dict(valid_loc_idxs[i] => coverage_vals[i] for i in eachindex(valid_loc_idxs))
        println("  Native mask coverage: mean=$(round(mean(coverage_vals), digits=4)), max=$(round(maximum(coverage_vals), digits=4))")
    end
    mean_mag_env = mean_mag_override_env(effective_mean_mag_profile)
    isdir(mean_mag_template_dir) || error("Mean-mag template directory not found: $mean_mag_template_dir (override with ENV[\"$mean_mag_env\"])")
    profile_mean_mag_catalog = load_profile_mean_mag_catalog(py_lsst, mean_mag_template_dir)
    println("  Mean-mag templates: $(length(profile_mean_mag_catalog.ids)) from $mean_mag_template_dir")
    if !isnothing(obs_frac)
        @warn "--obs_frac is ignored when --rubin_pipeline is enabled."
    end
end

println("Generating $n_samples samples ($n_blr BLR + $n_ad_only pure target)...")
t0 = time()

jldopen(output_path, "w") do f
    # Shared arrays
    f["times"]   = collect(range(0.0, t_max_days * 86400 / dt_seconds * dt_seconds,
                                  length=nT))   # times in seconds (matching real format)
    f["λ_array"] = BAND_WAVELENGTHS

    # Metadata
    f["metadata/n_samples"]    = n_samples
    f["metadata/dt_seconds"]   = dt_seconds
    f["metadata/dt_days"]      = 1.0   # observations at 1-day cadence
    f["metadata/total_days"]   = t_max_days
    f["metadata/total_years"]  = t_max_days / 365.25
    f["metadata/tf_pad_days"]  = τ_max
    f["metadata/tf_resolution"] = τ_res
    f["metadata/λ_array"]     = BAND_WAVELENGTHS
    f["metadata/seed"]        = seed
    f["metadata/n_blr"]       = n_blr
    f["metadata/n_ad_only"]   = n_ad_only
    f["metadata/n_failed"]    = 0
    f["metadata/sat_limit"]   = 15.5
    f["metadata/faint_limit"] = 24.5
    f["metadata/rubin_pipeline"] = rubin_pipeline_mode
    f["metadata/cadence_profile"] = cadence_profile
    f["metadata/mean_mag_profile_dir"] = mean_mag_template_dir
    f["metadata/redshifted_mode"] = redshifted_mode
    f["metadata/redshift_rate"] = redshift_rate
    f["metadata/redshift_max"] = redshift_max
    f["metadata/observer_balance_mode"] = observer_balance_mode
    f["metadata/latent_steps_per_day"] = sim_steps_per_day
    f["metadata/latent_dt_days"] = sim_dt_days
    f["metadata/simple_neg_lag_fraction"] = simple_neg_lag_fraction
    f["metadata/simple_chromatic_jitter_sigma"] = simple_chromatic_jitter_sigma
    f["metadata/amp_beta_min"] = amp_beta_min
    f["metadata/amp_beta_max"] = amp_beta_max
    f["metadata/target_normalization"] = "reference_band_u"
    f["metadata/default_target_tf"] = "pure"
    f["metadata/forward_response_model"] = FORWARD_RESPONSE_MODEL
    f["metadata/response_kappa_log10_sigma"] = RESPONSE_KAPPA_LOG10_SIGMA
    f["metadata/response_kappa_bounds"] = collect(RESPONSE_KAPPA_BOUNDS)
    f["metadata/response_min_flux"] = RESPONSE_MIN_FLUX
    f["metadata/variability_scale"] = effective_variability_scale
    f["metadata/variability_scale_source"] = variability_scale_source
    f["metadata/variability_calibration_status"] = "ampfix_smoke_calibrated_default_0p35"
    f["metadata/variability_target_metric"] = "sigma_excess_median"
    f["metadata/variability_target_sigma_excess_medians"] = variability_targets
    f["metadata/dense_obs_frac"] = dense_obs_frac
    f["metadata/dense_obs_target_max"] = dense_obs_target_max
    f["metadata/cadence_mode"] = rubin_pipeline_mode ?
                                 (dense_obs_frac > 0 ? "real_rubin_parquet_mixed_density" : "real_rubin_parquet") :
                                 (!isnothing(obs_frac) ? "random_obs_frac" :
                                  (sparse_mode ? "toy_rubin_like_sparse" : "dense_daily"))
    if rubin_pipeline_mode
        f["metadata/cadence_path"] = cadence_path
    end

    total_saved_obs = 0
    response_kappa_draws = Float64[]
    response_kappa_positives = Float64[]
    response_kappa_finals = Float64[]
    response_area_values = Float64[]
    response_fractional_rms_values = Float64[]
    response_positivity_count = 0
    response_backoff_count = 0

    for sample_idx in 1:n_samples
        # ── Choose TF parameters ────────────────────────────────────────
        width_ratio = 0.15 + rand(rng) * 0.20
        if continuous_mode
            # Random continuous Gaussian: τ ∈ [3, 100], σ proportional to τ
            τ_center = tau_min + rand(rng) * (tau_max - tau_min)
            σ_width  = τ_center * width_ratio
        else
            # Discrete classes: cycle through fixed centers/widths
            class_idx = div(sample_idx - 1, n_per_class) + 1
            τ_center  = TF_CENTERS[class_idx]
            σ_width   = TF_WIDTHS[class_idx]
        end
        # Choose shape: AD, exponential, or Gaussian
        shape_roll = rand(rng)
        ad_params_entry = nothing
        z_sample = 0.0
        stretch = 1.0
        has_neg_lag = false
        amp_beta = NaN   # continuous chromatic AREA exponent β; NaN for AD (physics-set amplitude)
        τ_tf_sample = τ_tf
        target_observer_balance = observer_balance_mode && continuous_mode && redshifted_mode
        # Side RNGs are derived deterministically from (seed, sample_idx) only —
        # never drawn from the main per-sample `rng`, so changing amp_beta_min/max
        # cannot shift the rest of that sample's random stream (neg-lag roll,
        # driving lightcurve, cadence, ...). See simple_chromatic_amp_factors.
        amp_rng = MersenneTwister(hash((seed, sample_idx, :amp_beta)))
        response_rng = MersenneTwister(hash((seed, sample_idx, :response_kappa)))
        # BLR parameter draws also get their own keyed side RNG: they used to come
        # from the (unseeded) global RNG, which made every BLR sample irreproducible.
        # Keeping them off the main `rng` also means adding/removing a BLR parameter
        # cannot shift the rest of the sample's stream.
        blr_params_rng = MersenneTwister(hash((seed, sample_idx, :blr_params)))
        # The BLR *gas* realization (cloud positions for :clouds models) gets its own
        # keyed seed. The kernel is built twice below — once inside BLR_contaminate for
        # the physics that goes into the light curves, once again to store the
        # diagnostic Ψ_BLR — and BOTH sites MUST construct a fresh MersenneTwister from
        # THIS SAME seed. If they ever diverge, the stored Ψ_BLR stops matching the
        # realization actually present in the data.
        blr_kernel_seed = hash((seed, sample_idx, :blr_kernel))
        response_kappa_drawn = sample_response_strength(response_rng)
        sample_log_mass = ad_log_mass_min + rand(rng) * (ad_log_mass_max - ad_log_mass_min)
        if ad_frac > 0 && shape_roll < ad_frac
            # Real AD transfer function from pre-generated pool
            if !true_ad_redshift_mode && redshifted_mode
                z_sample = sample_exponential_redshift(
                    ; rate=redshift_rate, z_max=redshift_max, rng=rng)
                stretch = 1.0 + z_sample
            end
            τ_target_ad = if target_observer_balance && !true_ad_redshift_mode
                τ_center / stretch
            else
                τ_center
            end
            ad_entry = if ad_balance && !isnothing(ad_balance_info)
                sample_balanced_ad_entry(rng, ad_pool, ad_balance_info, τ_target_ad)
            else
                ad_pool[rand(rng, 1:length(ad_pool))]
            end
            if true_ad_redshift_mode
                z_sample = ad_entry.z
                stretch = 1.0 + z_sample
                Ψ = copy(ad_entry.Ψ)
                τ_center = ad_entry.τ_center_obs
            else
                Ψ = redshifted_mode ? stretch_tf_observer_frame(ad_entry.Ψ, τ_tf, stretch) : copy(ad_entry.Ψ)
                τ_center = ad_entry.τ_center * stretch
            end
            σ_width  = 0.0  # not meaningful for AD TFs
            shape_type = "ad"
            ad_params_entry = ad_entry.params
            sample_log_mass = ad_params_entry.log_mass
        elseif exp_frac > 0 && shape_roll < ad_frac + exp_frac
            z_sample = redshifted_mode ? sample_exponential_redshift(
                ; rate=redshift_rate, z_max=redshift_max, rng=rng) : 0.0
            stretch = 1.0 + z_sample
            if target_observer_balance
                σ_width = τ_center * width_ratio
            else
                τ_center *= stretch
                σ_width *= stretch
            end
            simple_setup = build_toy_simple_tf_setup(:exponential, τ_center, σ_width;
                                                     lag_scale=stretch, rng=rng, amp_rng=amp_rng)
            τ_tf_sample = simple_setup.τ_tf
            Ψ = simple_setup.Ψ
            τ_center = simple_setup.τ_center
            has_neg_lag = simple_setup.has_neg_lag
            amp_beta = simple_setup.amp_beta
            shape_type = "exponential"
        else
            z_sample = redshifted_mode ? sample_exponential_redshift(
                ; rate=redshift_rate, z_max=redshift_max, rng=rng) : 0.0
            stretch = 1.0 + z_sample
            if target_observer_balance
                σ_width = τ_center * width_ratio
            else
                τ_center *= stretch
                σ_width *= stretch
            end
            simple_setup = build_toy_simple_tf_setup(:gaussian, τ_center, σ_width;
                                                     lag_scale=stretch, rng=rng, amp_rng=amp_rng)
            τ_tf_sample = simple_setup.τ_tf
            Ψ = simple_setup.Ψ
            τ_center = simple_setup.τ_center
            has_neg_lag = simple_setup.has_neg_lag
            amp_beta = simple_setup.amp_beta
            shape_type = "gaussian"
        end

        prefix = "samples/$sample_idx"
        has_blr = blr_flags[sample_idx]

        # Driving lightcurve
        driving_params = nothing
        if mixed_driving_mode
            driving, driving_params = generate_mixed_driving(
                rng; log_mass=sample_log_mass, z=z_sample,
                npoints=sim_nT, dt_days=sim_dt_days
            )
        else
            τ_drw_rest  = 100.0 + rand(rng) * 400.0   # 100-500 days
            SF_inf = 0.1 + rand(rng) * 0.3        # 0.1-0.4 mag
            τ_drw_obs = τ_drw_rest * stretch
            driving = generate_drw_driving(
                rng; τ_drw=τ_drw_obs, SF_inf=SF_inf,
                npoints=sim_nT, dt_days=sim_dt_days
            )
            driving_params = (psd_type="drw", tau=τ_drw_obs, tau_rest=τ_drw_rest,
                              SF_inf=SF_inf, std_mag=SF_inf / sqrt(2.0))
        end

        if abs(effective_variability_scale - 1.0) > 1e-12
            driving .*= effective_variability_scale
            driving_params = scale_driving_params(driving_params, effective_variability_scale)
        end

        # Ψ_AD remains the pure grading target. BLR is a nuisance in the input:
        # BLR samples are generated with an amplitude-bearing combined response,
        # which is stored separately as Ψ_contaminated for diagnostics only.
        Ψ_AD = copy(Ψ)
        Ψ_response = Ψ_AD
        blr_params = nothing
        Ψ_BLR = nothing
        Ψ_contam_target = nothing
        if has_blr
            ad_params_for_blr = if shape_type == "ad" && !isnothing(ad_params_entry)
                copy_ad_params_with_redshift(ad_params_entry, z_sample)
            else
                make_aux_ad_params(sample_log_mass, z_sample; rng=rng)
            end
            # BLR_contaminate returns a unit-area shape kernel. Reconstruct the
            # physical combined response amplitudes before convolution/storage.
            Ψ_contam_kernel, blr_params = ADtransfer.BLR_contaminate(
                τ_tf_sample, Ψ_AD, ad_params_for_blr;
                λ_array=BAND_WAVELENGTHS, rng=rng, params_rng=blr_params_rng,
                # MUST share blr_kernel_seed with the Ψ_BLR call below.
                kernel_rng=MersenneTwister(blr_kernel_seed)
            )
            Ψ_contam_target = contaminated_target_from_kernel(
                Ψ_contam_kernel, Ψ_AD, blr_params.blr_fractions)
            Ψ_response = Ψ_contam_target
            # Fresh MersenneTwister from the SAME blr_kernel_seed passed to
            # BLR_contaminate above, so this diagnostic kernel is bit-identical to the
            # one convolved into the light curves. Do not desynchronise these seeds.
            Ψ_BLR = ADtransfer.generate_BLR_transfer_function(
                blr_params, τ_tf_sample; rng=MersenneTwister(blr_kernel_seed))
        end

        # Render the additive fractional-flux response. Inter-band TF areas now
        # control observable fractional variability rather than a removable
        # magnitude zero-point.
        response_render = convolve_with_tf(
            driving, Ψ_response, τ_tf_sample;
            dt_days=sim_dt_days, kappa=response_kappa_drawn)
        reprocessed = response_render.mag
        response_kappa_positive = response_render.kappa_final
        response_kappa_final = response_kappa_positive
        response_min_flux = response_render.min_flux

        # The legacy toy path injects small photometric noise directly. When the
        # real Rubin pipeline is enabled, photometric noise is applied there instead.
        noise_σ = 0.005 + rand(rng) * 0.02
        if !rubin_pipeline_mode
            for b in 1:n_bands
                reprocessed[:, b] .+= noise_σ .* randn(rng, nT)
            end
        end

        # ── Store in JLD2 (matching generate_rubin_observations.jl format) ──
        f["$prefix/τ_tf"]     = τ_tf_sample
        f["$prefix/Ψ_AD"]    = Ψ_AD   # pure TF target
        f["$prefix/has_blr"]  = has_blr
        f["$prefix/has_neg_lag"] = has_neg_lag
        f["$prefix/chromatic_amp_beta"] = amp_beta
        f["$prefix/shape_type"] = shape_type
        if has_blr
            f["$prefix/Ψ_contaminated"] = Ψ_contam_target   # observed target (ref-band normalized)
            f["$prefix/Ψ_BLR"] = Ψ_BLR
            f["$prefix/blr_model_type"] = string(blr_params.model_type)
            f["$prefix/blr_amplitude"] = blr_params.blr_amplitude
            f["$prefix/blr_fractions"] = blr_params.blr_fractions
            f["$prefix/blr_r_mean"] = blr_params.r_mean
            f["$prefix/blr_mass_factor"] = blr_params.mass_factor
            f["$prefix/blr_inclination"] = blr_params.inclination
        end

        sample_backoff_scale = 1.0
        backoff_steps = 0

        # Per-band observations
        if rubin_pipeline_mode
            noise_seed = rand(rng, 1:10^8)
            loc_idx = rand(rng, valid_loc_idxs)
            obs_density_mode = "native"
            obs_density_source_loc_idxs = Int[loc_idx]
            obs_density_source_count = 1
            obs_density_base_coverage = get(valid_loc_coverages, loc_idx, NaN)
            obs_density_target_coverage = obs_density_base_coverage
            obs_density_realized_coverage = obs_density_base_coverage
            cadence_spec = nothing

            if dense_obs_frac > 0 && rand(rng) < dense_obs_frac
                obs_density_mode = "dense"
                target_hi = max(obs_density_base_coverage, dense_obs_target_max)
                obs_density_target_coverage = obs_density_base_coverage + rand(rng) * (target_hi - obs_density_base_coverage)
                cadence_seed = rand(rng, 1:10^8)
                cadence_spec = build_dense_cadence_spec(
                    py_lsst; cadence_path=cadence_path, base_loc_idx=loc_idx,
                    donor_loc_idxs=valid_loc_idxs, target_coverage=obs_density_target_coverage,
                    total_days=t_max_days, mask_radius=0.5, seed=cadence_seed
                )
                obs_density_realized_coverage = pyconvert(Float64, cadence_spec["coverage"])
                obs_density_source_count = pyconvert(Int, cadence_spec["n_source_locs"])
                obs_density_source_loc_idxs = pyconvert(Vector{Int}, cadence_spec["source_loc_idxs"])
            end

            cadence_sampled = sample_cadence_fluctuations(
                py_lsst, sim_t_grid, reprocessed;
                cadence_path=cadence_path, loc_idx=loc_idx, cadence_spec=cadence_spec
            )
            preferred_mean_mag_idx = (cadence_profile == "ddf" && effective_mean_mag_profile == "ddf" && obs_density_mode == "native") ? (loc_idx + 1) : nothing
            profile_mean_mag_sample = sample_profile_mean_mags(
                profile_mean_mag_catalog, cadence_sampled; rng=rng,
                preferred_idx=preferred_mean_mag_idx
            )
            while !profile_mean_mag_sample.feasible && backoff_steps < 12
                backoff_steps += 1
                sample_backoff_scale *= 0.85
                response_kappa_final *= 0.85
                backed_off = render_additive_response_from_raw(
                    response_render.raw_response;
                    kappa=response_kappa_final, min_flux=RESPONSE_MIN_FLUX)
                reprocessed = backed_off.mag
                response_min_flux = backed_off.min_flux
                cadence_sampled = sample_cadence_fluctuations(
                    py_lsst, sim_t_grid, reprocessed;
                    cadence_path=cadence_path, loc_idx=loc_idx, cadence_spec=cadence_spec
                )
                profile_mean_mag_sample = sample_profile_mean_mags(
                    profile_mean_mag_catalog, cadence_sampled; rng=rng,
                    preferred_idx=preferred_mean_mag_idx
                )
            end
            if !profile_mean_mag_sample.feasible
                @warn "No feasible empirical mean-mag vector found after variability backoff; using nearest-shift fallback."
            end
            mean_mag_vec = profile_mean_mag_sample.mean_mags
            mean_mag_dict = Dict(BAND_NAMES[i] => mean_mag_vec[i] for i in eachindex(BAND_NAMES))
            rubin_data = apply_real_rubin_pipeline(
                py_lsst, sim_t_grid, reprocessed, mean_mag_dict;
                cadence_path=cadence_path, loc_idx=loc_idx, cadence_spec=cadence_spec,
                noise_seed=noise_seed,
                rubin_m0=mean_mag_vec[1]
            )

            for band in BAND_NAMES
                prefix_band = "rubin_$(band)"
                f["$prefix/$(prefix_band)_t"] = rubin_data["$(prefix_band)_t"]
                f["$prefix/$(prefix_band)_mag"] = rubin_data["$(prefix_band)_mag"]
                f["$prefix/$(prefix_band)_mag_clean"] = rubin_data["$(prefix_band)_mag_clean"]
                f["$prefix/$(prefix_band)_err"] = rubin_data["$(prefix_band)_err"]
                f["$prefix/$(prefix_band)_m5"] = rubin_data["$(prefix_band)_m5"]
                f["$prefix/$(prefix_band)_n_obs"] = rubin_data["$(prefix_band)_n_obs"]
                f["$prefix/$(prefix_band)_n_sat"] = rubin_data["$(prefix_band)_n_sat"]
                f["$prefix/$(prefix_band)_n_faint"] = rubin_data["$(prefix_band)_n_faint"]
                total_saved_obs += rubin_data["$(prefix_band)_n_obs"]
            end

            f["$prefix/rubin_m0"] = rubin_data["rubin_m0"]
            f["$prefix/rubin_mean_mags"] = rubin_data["rubin_mean_mags"]
            f["$prefix/rubin_loc_idx"] = rubin_data["rubin_loc_idx"]
            f["$prefix/rubin_mean_mag_template_id"] = profile_mean_mag_sample.template_id
            f["$prefix/rubin_mean_mag_shift"] = profile_mean_mag_sample.shift
            f["$prefix/rubin_variability_backoff_scale"] = sample_backoff_scale
            f["$prefix/rubin_variability_backoff_steps"] = backoff_steps
            f["$prefix/rubin_obs_density_mode"] = obs_density_mode
            f["$prefix/rubin_obs_density_base_coverage"] = obs_density_base_coverage
            f["$prefix/rubin_obs_density_target_coverage"] = obs_density_target_coverage
            f["$prefix/rubin_obs_density_realized_coverage"] = obs_density_realized_coverage
            f["$prefix/rubin_obs_density_source_count"] = obs_density_source_count
            f["$prefix/rubin_obs_density_source_loc_idxs"] = obs_density_source_loc_idxs
        elseif sparse_mode
            # obs_frac mode: random fraction of points; otherwise Rubin cadence
            if !isnothing(obs_frac)
                obs_per_band = [sort(randperm(rng, nT)[1:round(Int, nT * obs_frac)])
                                for _ in 1:n_bands]
            else
                obs_per_band = generate_rubin_cadence(rng, t_grid)
            end
            m0 = 18.0 + rand(rng) * 3.0   # random base magnitude 18-21
            mean_mags = [m0 + 2.5 * log10(BAND_WAVELENGTHS[b] / λ_ref) for b in 1:n_bands]
            for (bi, band) in enumerate(BAND_NAMES)
                idx = obs_per_band[bi]
                f["$prefix/rubin_$(band)_t"]      = t_grid[idx]
                f["$prefix/rubin_$(band)_mag"]    = reprocessed[idx, bi] .+ mean_mags[bi]
                f["$prefix/rubin_$(band)_err"]    = fill(noise_σ, length(idx))
                f["$prefix/rubin_$(band)_n_obs"]  = length(idx)
                f["$prefix/rubin_$(band)_n_sat"]  = 0
                f["$prefix/rubin_$(band)_n_faint"] = 0
                total_saved_obs += length(idx)
            end
            f["$prefix/rubin_m0"]        = m0
            f["$prefix/rubin_mean_mags"] = mean_mags
        else
            # Dense: every day (no gaps)
            m0 = 18.0 + rand(rng) * 3.0   # random base magnitude 18-21
            mean_mags = [m0 + 2.5 * log10(BAND_WAVELENGTHS[b] / λ_ref) for b in 1:n_bands]
            for (bi, band) in enumerate(BAND_NAMES)
                f["$prefix/rubin_$(band)_t"]      = t_grid
                f["$prefix/rubin_$(band)_mag"]    = reprocessed[:, bi] .+ mean_mags[bi]
                f["$prefix/rubin_$(band)_err"]    = fill(noise_σ, nT)
                f["$prefix/rubin_$(band)_n_obs"]  = nT
                f["$prefix/rubin_$(band)_n_sat"]  = 0
                f["$prefix/rubin_$(band)_n_faint"] = 0
                total_saved_obs += nT
            end
            f["$prefix/rubin_m0"]        = m0
            f["$prefix/rubin_mean_mags"] = mean_mags
        end

        f["$prefix/response_kappa_drawn"] = response_kappa_drawn
        f["$prefix/response_kappa_positive"] = response_kappa_positive
        f["$prefix/response_kappa_final"] = response_kappa_final
        f["$prefix/response_positivity_limited"] = response_kappa_positive < response_kappa_drawn - 10eps(Float64)
        f["$prefix/response_min_flux"] = response_min_flux

        push!(response_kappa_draws, response_kappa_drawn)
        push!(response_kappa_positives, response_kappa_positive)
        push!(response_kappa_finals, response_kappa_final)
        response_positivity_count += response_kappa_positive < response_kappa_drawn - 10eps(Float64)
        response_backoff_count += backoff_steps > 0
        response_areas = vec(sum(Ψ_response, dims=1))
        response_rms = vec(std(response_render.raw_response, dims=1)) .* response_kappa_final
        append!(response_area_values, response_areas)
        append!(response_fractional_rms_values, response_rms)

        # Driving lightcurve
        drv_store_step = max(1, round(Int, 0.1 / sim_dt_days))
        f["$prefix/driving_mag"]    = driving[1:drv_store_step:end]
        f["$prefix/driving_psd_type"] = driving_params.psd_type
        f["$prefix/driving_std_mag"] = driving_params.std_mag
        if driving_params.psd_type == "drw"
            f["$prefix/driving_tau"] = driving_params.tau
            f["$prefix/driving_tau_rest"] = driving_params.tau_rest
            f["$prefix/driving_SF_inf"] = driving_params.SF_inf
        else
            f["$prefix/driving_alpha_L"] = driving_params.alpha_L
            f["$prefix/driving_alpha_H"] = driving_params.alpha_H
            f["$prefix/driving_log_nu_b"] = driving_params.log_nu_b
            f["$prefix/driving_log_nu_b_rest"] = driving_params.log_nu_b_rest
        end

        # AD params (real for AD TFs, dummy otherwise)
        if shape_type == "ad" && !isnothing(ad_params_entry)
            f["$prefix/log_mass"]     = ad_params_entry.log_mass
            f["$prefix/spin"]        = ad_params_entry.spin
            f["$prefix/inclination"] = ad_params_entry.inclination
            f["$prefix/redshift"]    = z_sample
        else
            f["$prefix/log_mass"]     = sample_log_mass
            f["$prefix/spin"]        = 0.0
            f["$prefix/inclination"] = 30.0
            f["$prefix/redshift"]    = z_sample
        end

        # Shape params for annotation
        f["$prefix/shape_τ_center"] = τ_center
        f["$prefix/shape_σ"]       = σ_width

        if sample_idx % 100 == 0
            rate = sample_idx / (time() - t0)
            println("  [$sample_idx/$n_samples]  $(round(rate, digits=0)) samples/s")
        end
    end

    f["metadata/N_obs"] = total_saved_obs
    f["metadata/response_kappa_drawn_median"] = median(response_kappa_draws)
    f["metadata/response_kappa_positive_median"] = median(response_kappa_positives)
    f["metadata/response_kappa_final_median"] = median(response_kappa_finals)
    f["metadata/response_positivity_limited_fraction"] = response_positivity_count / n_samples
    f["metadata/response_variability_backoff_fraction"] = response_backoff_count / n_samples
    valid_response_diag = (response_area_values .> 0.0) .& (response_fractional_rms_values .> 0.0)
    response_area_rms_corr = count(valid_response_diag) > 1 ?
        cor(log.(response_area_values[valid_response_diag]),
            log.(response_fractional_rms_values[valid_response_diag])) : NaN
    f["metadata/response_logarea_logrms_correlation"] = response_area_rms_corr
    println("  Response diagnostics: κ median=$(round(median(response_kappa_finals), digits=3)), " *
            "positivity limited=$(round(100response_positivity_count / n_samples, digits=2))%, " *
            "Rubin backoff=$(round(100response_backoff_count / n_samples, digits=2))%, " *
            "corr(log area, log fractional RMS)=$(round(response_area_rms_corr, digits=3))")
end

elapsed = round(time() - t0, digits=1)
println("\nDone: $n_samples samples saved to $output_path in $(elapsed)s")
if continuous_mode
    gauss_pct2 = round(Int, (1 - exp_frac - ad_frac) * 100)
    parts2 = String[]
    if gauss_pct2 > 0; push!(parts2, "$(gauss_pct2)% Gaussian"); end
    if exp_frac > 0; push!(parts2, "$(round(Int, exp_frac*100))% exponential"); end
    if ad_frac > 0; push!(parts2, "$(round(Int, ad_frac*100))% AD"); end
    shape_desc = length(parts2) > 1 ? "mixed ($(join(parts2, ", ")))" : parts2[1]
    println("  Continuous $shape_desc TFs: τ ∈ [$tau_min, $tau_max] days")
else
    println("  Classes: $(["τ=$(TF_CENTERS[i])d, σ=$(TF_WIDTHS[i])d" for i in 1:n_classes])")
end
if rubin_pipeline_mode
    println("  Observations: real Rubin cadence/noise from parquet")
elseif sparse_mode
    println("  Sparse observations: Rubin-like cadence (seasonal gaps)")
else
    println("  Dense observations: $nT points/band (no gaps)")
end
if redshifted_mode
    println("  TF/driving timescales were dilated into observer frame with z_max=$redshift_max")
end
println()
println("Train with:")
println("  julia training/ad/train_rubin.jl $output_path toy_models/ --no_color --no_drw \\")
println("      --arch unet_attn_prog_tuned_ms --epochs 50 --max_channels 16 --batch_size 32 \\")
println("      --n_augment 1 --n_ensemble 1 --nT_out 100 --dt_out 0.5 --nT_neg 0 --y_scale 50")
println("  (--no_drw is required for toy data: there is no DRW Python sampler available;")
println("   without it loadRubinData will try to call PythonCall and fail to load the LSST module.)")
