module BLRTransferFunctions

using BroadLineRegions
using Distributions
using JLD2
using Random
using SHA
using Statistics

using ..BLRCommon

export TF_NATIVE_TAU, TF_FAMILIES, PARAMETRIC_SUBTYPES,
       PARAMETRIC_NEGATIVE_FRACTION, NEGATIVE_LAG_MIN_MASS,
       CLOUD_PRIOR_VERSION, CLOUD_RNG_VERSION,
       PHYSICAL_ANTIALIAS_VERSION, PHYSICAL_ANTIALIAS_SETTINGS,
       DEFAULT_N_CLOUDS_SHORT, DEFAULT_N_CLOUDS_LONG,
       DEFAULT_DISKWIND_NR, DEFAULT_DISKWIND_NPHI,
       CLOUD_CORE_FRACTION, CLOUD_SUPPORT_FRACTION, CLOUD_MIN_RETAINED_WEIGHT,
       CLOUD_MIN_RETAINED_PER_SUPPORT, CLOUD_MAX_SPLIT_DISTANCE,
       sample_cloud_parameters, cloud_quality_metrics,
       validate_cloud_quality, sample_tf, sample_parametric_tf,
       sample_physical_tf, hybridize_tf, split_safe_hybrid_plan,
       build_hybridized_pool, build_tf_pool, write_tf_pool,
       write_hybridized_pool,
       write_tf_pool_parts, merge_tf_pool_parts

const TF_NATIVE_TAU = collect(-8.0:1.0:300.0)
const TF_FAMILIES = (:parametric, :diskwind, :cloud)
const PARAMETRIC_SUBTYPES = (:ridge, :gaussian_ellipse, :exponential_ellipse,
                             :separable_exponential, :gaussian_blobs)
const PARAMETRIC_NEGATIVE_FRACTION = 0.10
const NEGATIVE_LAG_MIN_MASS = 0.05
const CLOUD_PRIOR_VERSION = "pancoast_coretail_v1"
const CLOUD_RNG_VERSION = "philox_per_cloud_v1"
const PHYSICAL_ANTIALIAS_VERSION = "conservative_neighbor_diffusion_v1"
const PHYSICAL_ANTIALIAS_SETTINGS = (
    diskwind_short=(velocity=0.0, lag=0.0),
    diskwind_long=(velocity=0.0, lag=0.125),
    cloud_short=(velocity=0.0625, lag=0.0),
    cloud_long=(velocity=0.0625, lag=0.125),
)
const DEFAULT_N_CLOUDS_SHORT = 100_000
const DEFAULT_N_CLOUDS_LONG = 250_000
const DEFAULT_DISKWIND_NR = 256
const DEFAULT_DISKWIND_NPHI = 512
const CLOUD_CORE_FRACTION = 0.8
const CLOUD_SUPPORT_FRACTION = 1e-4
const CLOUD_MIN_RETAINED_WEIGHT = 0.5
const CLOUD_MIN_RETAINED_PER_SUPPORT = 8.0
const CLOUD_MAX_SPLIT_DISTANCE = 0.25

_loguniform(rng, lo, hi) = exp(rand(rng, Uniform(log(lo), log(hi))))

function _validate_quality_thresholds(min_retained_weight::Real,
                                      min_retained_per_support::Real,
                                      max_split_distance::Real)
    0 <= min_retained_weight <= 1 ||
        error("Minimum retained weight must lie in [0,1]")
    min_retained_per_support > 0 ||
        error("Minimum retained clouds per supported cell must be positive")
    0 <= max_split_distance <= 1 ||
        error("Maximum split distance must lie in [0,1]")
    return true
end

function _cloud_count(tier::Symbol; n_clouds::Union{Nothing,Int}=nothing,
                      n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                      n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG)
    count = isnothing(n_clouds) ?
        (tier == :short ? n_clouds_short : tier == :long ? n_clouds_long :
         error("Unknown lag tier $tier")) : n_clouds
    count > 0 || error("Cloud count must be positive")
    return count
end

function _cloud_counts(; n_clouds::Union{Nothing,Int}=nothing,
                       n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                       n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG)
    short = _cloud_count(:short; n_clouds, n_clouds_short, n_clouds_long)
    long = _cloud_count(:long; n_clouds, n_clouds_short, n_clouds_long)
    return (short=short, long=long)
end

function _line_profile(rng, v)
    sigma_v = rand(rng, Uniform(1_500.0, 4_500.0))
    if rand(rng) < 0.2
        peak = rand(rng, Uniform(1_000.0, 5_000.0))
        width = rand(rng, Uniform(700.0, 2_000.0))
        p = @. exp(-0.5 * ((v - peak) / width)^2) + exp(-0.5 * ((v + peak) / width)^2)
        profile_kind = "double"
    else
        p = @. exp(-0.5 * (v / sigma_v)^2)
        profile_kind = "gaussian"
    end
    skew = rand(rng, Uniform(-0.3, 0.3))
    p .*= clamp.(1 .+ skew .* v ./ maximum(abs, v), 0.1, Inf)
    p ./= sum(p)
    return p, (profile_kind=profile_kind, sigma_v=sigma_v, skew=skew)
end

function _tier_scale(rng, tier::Symbol)
    tier == :short && return _loguniform(rng, 8.0, 55.0)
    tier == :long && return _loguniform(rng, 95.0, 190.0)
    error("Unknown lag tier $tier")
end

function _physical_tier_scale(rng, tier::Symbol)
    # BLR.jl geometries have broad delay tails around their nominal mean radius.
    # These narrower scale draws keep >=98% of the evaluated map inside 250 d;
    # classification still uses the measured tau99, never this proposal value.
    tier == :short && return _loguniform(rng, 6.0, 36.0)
    tier == :long && return _loguniform(rng, 70.0, 120.0)
    error("Unknown lag tier $tier")
end

function _tier_matches(tau99::Real, tier::Symbol)
    tier == :short && return tau99 <= 80.0
    tier == :long && return 80.0 < tau99 <= 250.0
    return false
end

function _neighbor_diffusion_axis(input::AbstractMatrix, mixing::Real, axis::Int;
                                  first_index::Int=1)
    0 <= mixing <= 0.5 || error("Anti-alias mixing must lie in [0,0.5]")
    axis in (1, 2) || error("Anti-alias axis must be 1 or 2")
    output = Float64.(input)
    mixing == 0 && return output
    source = copy(output)
    if axis == 1
        1 <= first_index <= size(source, 1) || error("Invalid first velocity index")
        for j in axes(source, 2), i in first_index:size(source, 1)-1
            flux = mixing * (source[i + 1, j] - source[i, j])
            output[i, j] += flux
            output[i + 1, j] -= flux
        end
    else
        1 <= first_index <= size(source, 2) || error("Invalid first lag index")
        for j in first_index:size(source, 2)-1, i in axes(source, 1)
            flux = mixing * (source[i, j + 1] - source[i, j])
            output[i, j] += flux
            output[i, j + 1] -= flux
        end
    end
    minimum(output) >= -10eps(Float64) || error("Anti-alias diffusion became negative")
    output .= max.(output, 0.0)
    isapprox(sum(output), sum(source); rtol=1e-12, atol=1e-12) ||
        error("Anti-alias diffusion did not conserve response mass")
    return output
end

"""
Apply one conservative nearest-neighbor diffusion step at the native output resolution.

The operator preserves non-negativity and total response mass. Lag smoothing begins at
zero days, so causal physical responses cannot leak into the negative-lag bins. A mixing
value of 0.125 has an effective width of 0.5 pixel for an isolated impulse.
"""
function _antialias_physical_response(raw::AbstractMatrix, tau::AbstractVector;
                                      velocity_mixing::Real,
                                      lag_mixing::Real)
    size(raw, 2) == length(tau) || error("Response/lag-grid mismatch")
    zero_index = findfirst(t -> t >= -eps(Float64), tau)
    isnothing(zero_index) && error("Physical response grid has no nonnegative lag")
    negative = 1:zero_index-1
    total = sum(max.(Float64.(raw), 0.0))
    total > 0 || error("Cannot anti-alias an empty physical response")
    negative_mass = isempty(negative) ? 0.0 : sum(abs, view(raw, :, negative))
    negative_mass <= 1e-12 * total ||
        error("Causal physical response has negative-lag mass before anti-aliasing")

    smoothed = Float64.(raw)
    isempty(negative) || (smoothed[:, negative] .= 0.0)
    smoothed = _neighbor_diffusion_axis(smoothed, velocity_mixing, 1)
    smoothed = _neighbor_diffusion_axis(smoothed, lag_mixing, 2;
                                        first_index=zero_index)
    isempty(negative) || all(iszero, view(smoothed, :, negative)) ||
        error("Physical anti-aliasing leaked into negative lags")
    return smoothed
end

function _physical_antialias_settings(family::Symbol, tier::Symbol)
    family in (:diskwind, :cloud) || error("Anti-aliasing requires a physical family")
    tier in (:short, :long) || error("Unknown physical lag tier $tier")
    return getproperty(PHYSICAL_ANTIALIAS_SETTINGS, Symbol(family, :_, tier))
end

_physical_antialias_contract_settings() = Float64[
    PHYSICAL_ANTIALIAS_SETTINGS.diskwind_short.velocity,
    PHYSICAL_ANTIALIAS_SETTINGS.diskwind_short.lag,
    PHYSICAL_ANTIALIAS_SETTINGS.diskwind_long.velocity,
    PHYSICAL_ANTIALIAS_SETTINGS.diskwind_long.lag,
    PHYSICAL_ANTIALIAS_SETTINGS.cloud_short.velocity,
    PHYSICAL_ANTIALIAS_SETTINGS.cloud_short.lag,
    PHYSICAL_ANTIALIAS_SETTINGS.cloud_long.velocity,
    PHYSICAL_ANTIALIAS_SETTINGS.cloud_long.lag,
]

function _finalize_tf(raw::AbstractMatrix, tau::AbstractVector, family::Symbol,
                      tier::Symbol, params;
                      expected_negative::Union{Nothing,Bool}=nothing)
    size(raw) == (N_V, length(tau)) || error("Unexpected response shape $(size(raw))")
    psi = max.(Float64.(raw), 0.0)
    all(isfinite, psi) || error("$family response contains non-finite values")
    peak = maximum(psi)
    peak > 0 || error("$family response is empty")
    psi[psi .< peak * 1e-12] .= 0.0

    negative = tau .< 0
    negative_mass_fraction = any(negative) ? sum(psi[:, negative]) / sum(psi) : 0.0
    peak_index = argmax(psi)
    peak_lag = Float64(tau[Tuple(peak_index)[2]])
    if expected_negative === true
        negative_mass_fraction >= NEGATIVE_LAG_MIN_MASS || error(
            "$family negative-lag response has only $negative_mass_fraction mass below zero")
        peak_lag < 0 || error("$family negative-lag response does not peak below zero")
    elseif expected_negative === false
        negative_mass_fraction <= 1e-12 || error(
            "$family causal response has negative-lag mass $negative_mass_fraction")
    end

    fraction = target_mass_fraction(psi, tau)
    tau99 = tau_quantile(psi, tau, 0.99)
    fraction >= 0.98 || error("$family response has only $fraction of its mass in the output window")
    _tier_matches(tau99, tier) || error("$family response tau99=$tau99 does not match $tier")

    dt = length(tau) > 1 ? tau[2] - tau[1] : 1.0
    psi_response = psi ./ (sum(psi) * dt)
    psi_target = normalize_psi!(Float32.(copy(psi)))
    profile = velocity_marginal(psi_response)
    profile ./= sum(profile)

    return (
        psi_target=psi_target,
        psi_response=Float32.(psi_response),
        mean_profile=Float32.(profile),
        tau_native=Float64.(tau),
        family=family,
        tier=tier,
        tau99=Float64(tau99),
        mass_fraction=Float64(fraction),
        params=merge(params, (family=String(family), tier=String(tier),
                             tau99=Float64(tau99), peak_lag,
                             negative_mass_fraction=Float64(negative_mass_fraction),
                             has_negative_lag=negative_mass_fraction >=
                                 NEGATIVE_LAG_MIN_MASS)),
    )
end

function _ellipse_radius_squared(v, tau, velocity_center, lag_center,
                                 velocity_width, lag_width, angle)
    # Rotate in image-pixel coordinates before applying the two axis widths.
    # Rotating already-standardized coordinates would cancel algebraically and
    # leave `angle` with no effect on the morphology.
    velocity_step = v[2] - v[1]
    lag_step = tau[2] - tau[1]
    x = (reshape(v, :, 1) .- velocity_center) ./ velocity_step
    y = (reshape(tau, 1, :) .- lag_center) ./ lag_step
    major_width = velocity_width / velocity_step
    minor_width = lag_width / lag_step
    cosine, sine = cos(angle), sin(angle)
    major = (cosine .* x .+ sine .* y) ./ major_width
    minor = (-sine .* x .+ cosine .* y) ./ minor_width
    return major .^ 2 .+ minor .^ 2
end

function _parametric_center(rng, tier::Symbol, negative_lag::Bool)
    # Keep resolved negative peaks comfortably inside the model's -8 d edge.
    negative_lag && return rand(rng, Uniform(-4.5, -2.0))
    return _tier_scale(rng, tier)
end

function _parametric_width_tau(rng, center, tier::Symbol, negative_lag::Bool)
    negative_lag && return rand(rng, Uniform(1.0, 1.5))
    upper = tier == :short ? 0.24 : 0.16
    return max(1.5, rand(rng, Uniform(0.08, upper)) * center)
end

function _sample_ridge(rng, v, tau, tier, negative_lag)
    profile, profile_params = _line_profile(rng, v)
    center0 = _parametric_center(rng, tier, negative_lag)
    v0 = rand(rng, Uniform(2_000.0, 6_000.0))
    tilted = rand(rng) < 0.4
    tilt_sign = rand(rng, (-1.0, 1.0))
    tilt_frac = tilted ? rand(rng, Uniform(0.1, 0.45)) : 0.0
    kernel_kind = rand(rng, ("gaussian", "exponential"))
    raw = zeros(Float64, N_V, length(tau))
    width_frac = rand(rng, Uniform(0.08, tier == :short ? 0.22 : 0.16))
    negative_curvature = negative_lag ? rand(rng, Uniform(0.0, 3.0)) : 0.0
    negative_width = negative_lag ? rand(rng, Uniform(1.0, 1.5)) : 0.0
    for (iv, velocity) in enumerate(v)
        center = if negative_lag
            center0 + negative_curvature * (velocity / 10_000)^2
        else
            center0 / (1 + (velocity / v0)^2) +
                tilt_sign * (velocity / 10_000) * center0 * tilt_frac
        end
        !negative_lag && (center = max(center, 0.5))
        width = negative_lag ? negative_width :
                max(1.5, width_frac * center)
        if kernel_kind == "gaussian"
            raw[iv, :] .= profile[iv] .* exp.(-0.5 .* ((tau .- center) ./ width) .^ 2)
        else
            start = negative_lag ? center : max(0.0, center - width)
            raw[iv, :] .= profile[iv] .* ifelse.(
                tau .>= start, exp.(-(tau .- start) ./ width), 0.0)
        end
    end
    return raw, merge(profile_params,
        (tau0=center0, v0, width_frac, tilted, tilt_sign, tilt_frac, kernel_kind,
         negative_curvature, negative_width))
end

function _sample_ellipse(rng, v, tau, tier, negative_lag, radial_kind::Symbol)
    lag_center = _parametric_center(rng, tier, negative_lag)
    velocity_center = rand(rng, Uniform(-4_000.0, 4_000.0))
    velocity_width = rand(rng, Uniform(800.0, 3_800.0))
    lag_width = _parametric_width_tau(rng, lag_center, tier, negative_lag)
    angle_limit = negative_lag ? 0.08 : pi / 2
    angle = rand(rng, Uniform(-angle_limit, angle_limit))
    radius_squared = _ellipse_radius_squared(
        v, tau, velocity_center, lag_center, velocity_width, lag_width, angle)
    raw = radial_kind == :gaussian ? exp.(-0.5 .* radius_squared) :
          exp.(-sqrt.(radius_squared))
    return raw, (; velocity_center, lag_center, velocity_width, lag_width,
                  angle, radial_kind=String(radial_kind))
end

function _sample_separable_exponential(rng, v, tau, tier, negative_lag)
    lag_center = _parametric_center(rng, tier, negative_lag)
    velocity_center = rand(rng, Uniform(-4_000.0, 4_000.0))
    velocity_width = rand(rng, Uniform(800.0, 3_500.0))
    lag_width = _parametric_width_tau(rng, lag_center, tier, negative_lag)
    velocity_term = exp.(-abs.(v .- velocity_center) ./ velocity_width)
    lag_term = exp.(-abs.(tau .- lag_center) ./ lag_width)
    return velocity_term .* permutedims(lag_term),
           (; velocity_center, lag_center, velocity_width, lag_width)
end


function _sample_gaussian_blobs(rng, v, tau, tier, negative_lag)
    n_blobs = rand(rng, 2:4)
    weights = rand(rng, Dirichlet(fill(2.0, n_blobs)))
    negative_lag && (weights[1] = max(weights[1], 0.55); weights ./= sum(weights))
    raw = zeros(Float64, length(v), length(tau))
    blob_params = NamedTuple[]
    base_center = _parametric_center(rng, tier, negative_lag)
    for blob in 1:n_blobs
        lag_center = if negative_lag && blob == 1
            base_center
        elseif negative_lag
            clamp(base_center + randn(rng) * 2.0, -5.5, 8.0)
        else
            clamp(base_center * exp(0.35 * randn(rng)), 0.5,
                  tier == :short ? 65.0 : 220.0)
        end
        velocity_center = rand(rng, Uniform(-6_000.0, 6_000.0))
        velocity_width = rand(rng, Uniform(800.0, 3_200.0))
        lag_width = _parametric_width_tau(rng, max(abs(lag_center), 1.0),
                                          tier, negative_lag)
        angle_limit = negative_lag ? 0.08 : pi / 2
        angle = rand(rng, Uniform(-angle_limit, angle_limit))
        radius_squared = _ellipse_radius_squared(
            v, tau, velocity_center, lag_center, velocity_width, lag_width, angle)
        raw .+= weights[blob] .* exp.(-0.5 .* radius_squared)
        push!(blob_params, (; weight=weights[blob], velocity_center, lag_center,
                            velocity_width, lag_width, angle))
    end
    return raw, (n_blobs, blobs=blob_params)
end

function sample_parametric_tf(rng::AbstractRNG, tier::Symbol;
                              subtype::Union{Nothing,Symbol}=nothing,
                              negative_lag::Bool=false)
    negative_lag && tier != :short && error("Negative-lag parametric maps must be short-tier")
    v = velocity_grid()
    tau = TF_NATIVE_TAU
    selected = isnothing(subtype) ? rand(rng, PARAMETRIC_SUBTYPES) : subtype
    selected in PARAMETRIC_SUBTYPES || error("Unknown parametric subtype $selected")
    raw, shape_params = if selected == :ridge
        _sample_ridge(rng, v, tau, tier, negative_lag)
    elseif selected == :gaussian_ellipse
        _sample_ellipse(rng, v, tau, tier, negative_lag, :gaussian)
    elseif selected == :exponential_ellipse
        _sample_ellipse(rng, v, tau, tier, negative_lag, :exponential)
    elseif selected == :separable_exponential
        _sample_separable_exponential(rng, v, tau, tier, negative_lag)
    else
        _sample_gaussian_blobs(rng, v, tau, tier, negative_lag)
    end
    !negative_lag && (raw[:, tau .< 0] .= 0)
    params = merge(shape_params,
        (subtype=String(selected), requested_negative_lag=negative_lag))
    return _finalize_tf(raw, tau, :parametric, tier, params;
                        expected_negative=negative_lag)
end

"""Draw the geometry and Pancoast-style kinematics for one cloud population."""
function sample_cloud_parameters(rng::AbstractRNG, rbar::Real;
                                 core_fraction::Real=CLOUD_CORE_FRACTION)
    0 <= core_fraction <= 1 || error("Cloud core fraction must lie in [0,1]")
    component = rand(rng) < core_fraction ? :core : :broad
    if component == :core
        beta = rand(rng, Uniform(0.4, 1.5))
        inner_fraction = rand(rng, Uniform(0.1, 0.7))
        opening = rand(rng, Uniform(10.0, 60.0)) * pi / 180
        inclination = rand(rng, Uniform(5.0, 60.0)) * pi / 180
    else
        beta = rand(rng, Uniform(0.2, 2.5))
        inner_fraction = rand(rng, Uniform(0.0, 0.8))
        opening = rand(rng, Uniform(10.0, 75.0)) * pi / 180
        inclination = rand(rng, Uniform(5.0, 75.0)) * pi / 180
    end
    gamma = rand(rng, Uniform(1.0, 5.0))
    xi = rand(rng)
    kappa = rand(rng, Uniform(-0.5, 0.5))
    f_ellipse = rand(rng)
    flow_direction = rand(rng, Bool) ? :inflow : :outflow
    f_flow = flow_direction == :inflow ? 0.25 : 0.75
    theta_e = rand(rng, Uniform(0.0, 90.0)) * pi / 180

    # Pancoast et al. (2014), Table 1: the radial and turbulent widths are
    # log-uniform over 0.001--0.1, while angular widths are log-uniform over
    # 0.001--1 rad. A shared linear 0.1--0.8 draw ejects most clouds from the
    # fixed velocity window and turns the retained histogram into shot noise.
    sigma_rho_radial = _loguniform(rng, 0.001, 0.1)
    sigma_rho_circular = _loguniform(rng, 0.001, 0.1)
    sigma_theta_radial = _loguniform(rng, 0.001, 1.0)
    sigma_theta_circular = _loguniform(rng, 0.001, 1.0)
    sigma_turbulence = _loguniform(rng, 0.001, 0.1)
    cloud_seed = rand(rng, UInt64)
    return (
        cloud_prior_version=CLOUD_PRIOR_VERSION,
        cloud_rng_version=CLOUD_RNG_VERSION,
        prior_component=String(component),
        rbar=Float64(rbar), beta, inner_fraction, opening, gamma, xi, inclination,
        kappa, f_ellipse, f_flow, flow_direction=String(flow_direction), theta_e,
        sigma_rho_radial, sigma_rho_circular,
        sigma_theta_radial, sigma_theta_circular, sigma_turbulence,
        cloud_seed,
    )
end

function _build_cloud_model(params, n_clouds::Int)
    return BroadLineRegions.cloudModel(
        n_clouds;
        μ=params.rbar, β=params.beta, F=params.inner_fraction, θₒ=params.opening,
        γ=params.gamma, ξ=params.xi, i=params.inclination,
        I=BroadLineRegions.cloudIntensity,
        v=BroadLineRegions.vCloudTurbulentEllipticalFlow,
        rng=:philox, seed=params.cloud_seed, parallel=false,
        κ=params.kappa, fEllipse=params.f_ellipse, fFlow=params.f_flow,
        θₑ=params.theta_e,
        σρᵣ=params.sigma_rho_radial, σρc=params.sigma_rho_circular,
        σΘᵣ=params.sigma_theta_radial, σΘc=params.sigma_theta_circular,
        σₜ=params.sigma_turbulence, τ=0.0,
    )
end

function _physical_model(rng, family::Symbol, rbar::Float64;
                         n_clouds::Int, nr::Int, nphi::Int,
                         core_fraction::Real=CLOUD_CORE_FRACTION)
    if family == :diskwind
        inclination = rand(rng, Uniform(5.0, 75.0)) * pi / 180
        rfac = rand(rng, Uniform(2.0, 40.0))
        alpha = rand(rng, Uniform(0.0, 2.0))
        # Avoid the analytic singular values enforced by BroadLineRegions.
        abs(alpha - 0.5) < 1e-6 && (alpha += 1e-3)
        abs(alpha - 1.5) < 1e-6 && (alpha += 1e-3)
        f = rand(rng, 4)
        model = BroadLineRegions.DiskWindModel(
            rbar, rfac, alpha, inclination;
            nr=nr, nϕ=nphi, scale=:log,
            f1=f[1], f2=f[2], f3=f[3], f4=f[4], reflect=false, τ=5.0,
        )
        return model, (rbar=rbar, rfac=rfac, alpha=alpha, inclination=inclination,
                       f1=f[1], f2=f[2], f3=f[3], f4=f[4], nr=nr, nphi=nphi,
                       n_grid_points=nr * nphi)
    elseif family == :cloud
        params = sample_cloud_parameters(rng, rbar; core_fraction)
        return _build_cloud_model(params, n_clouds), merge(params, (n_clouds=n_clouds,))
    end
    error("Unknown physical family $family")
end

function _accumulate_cloud!(hist::AbstractMatrix, v, delays, weights,
                            v_edges::AbstractVector, t_edges::AbstractVector,
                            indices)
    nv = length(v_edges) - 1
    nt = length(t_edges) - 1
    @inbounds for index in indices
        vi = v[index]
        ti = delays[index]
        weight = weights[index]
        (isfinite(vi) && isfinite(ti) && isfinite(weight) && weight > 0) || continue
        (vi <= first(v_edges) || vi >= last(v_edges)) && continue
        (ti <= first(t_edges) || ti >= last(t_edges)) && continue
        iv = searchsortedfirst(v_edges, vi) - 1
        it = searchsortedfirst(t_edges, ti) - 1
        1 <= iv <= nv && 1 <= it <= nt && (hist[iv, it] += weight)
    end
    return hist
end

"""Measure weight retention, sampling density, and odd/even cloud-map stability."""
function cloud_quality_metrics(model, raw::AbstractMatrix, rs_day::Real;
                               support_fraction::Real=CLOUD_SUPPORT_FRACTION)
    0 < support_fraction < 1 || error("Cloud support fraction must lie in (0,1)")
    rs_day > 0 || error("rs_day must be positive")

    v = vec(BroadLineRegions.getVariable(model, :v; flatten=true))
    delays = vec(BroadLineRegions.getVariable(model, BroadLineRegions.t; flatten=true))
    intensity = vec(BroadLineRegions.getVariable(model, :I; flatten=true))
    area = vec(BroadLineRegions.getVariable(model, :ΔA; flatten=true))
    length(v) == length(delays) == length(intensity) == length(area) ||
        error("Cloud particle arrays have inconsistent lengths")
    weights = intensity .* area
    finite = isfinite.(v) .& isfinite.(delays) .& isfinite.(weights) .& (weights .> 0)
    total_weight = sum(weights[finite])
    total_weight > 0 || error("Cloud model has no finite positive weight")

    v_edges = velocity_edges_c()
    dt = TF_NATIVE_TAU[2] - TF_NATIVE_TAU[1]
    t_edges_days = vcat(first(TF_NATIVE_TAU) - dt / 2, TF_NATIVE_TAU .+ dt / 2)
    t_edges = t_edges_days ./ rs_day
    velocity_keep = finite .& (v .> first(v_edges)) .& (v .< last(v_edges))
    lag_keep = finite .& (delays .> first(t_edges)) .& (delays .< last(t_edges))
    retained = velocity_keep .& lag_keep
    output_last_day = last(lag_grid()) + 0.5
    output_keep = velocity_keep .& (delays .> first(t_edges)) .&
                  (delays .< output_last_day / rs_day)

    peak = maximum(raw)
    peak > 0 || error("Cloud response is empty")
    supported_cells = count(>(peak * support_fraction), raw)
    supported_cells > 0 || error("Cloud response has no supported cells")
    retained_clouds = count(retained)
    retained_per_support = retained_clouds / supported_cells

    odd = zeros(Float64, size(raw))
    even = zeros(Float64, size(raw))
    _accumulate_cloud!(odd, v, delays, weights, v_edges, t_edges, 1:2:length(v))
    _accumulate_cloud!(even, v, delays, weights, v_edges, t_edges, 2:2:length(v))
    sum_odd = sum(odd)
    sum_even = sum(even)
    sum_odd > 0 && sum_even > 0 || error("One cloud half has no retained response")
    odd ./= sum_odd
    even ./= sum_even
    split_distance = sum(abs, odd .- even) / 2

    return (
        quality_velocity_weight_fraction=Float64(sum(weights[velocity_keep]) / total_weight),
        quality_lag_weight_fraction=Float64(sum(weights[lag_keep]) / total_weight),
        quality_retained_weight_fraction=Float64(sum(weights[retained]) / total_weight),
        quality_output_weight_fraction=Float64(sum(weights[output_keep]) / total_weight),
        quality_retained_clouds=retained_clouds,
        quality_supported_cells=supported_cells,
        quality_retained_per_support=Float64(retained_per_support),
        quality_split_distance=Float64(split_distance),
        quality_support_fraction=Float64(support_fraction),
    )
end

"""Reject cloud maps dominated by window truncation or finite-particle shot noise."""
function validate_cloud_quality(metrics;
                                min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                                min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                                max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE)
    _validate_quality_thresholds(min_retained_weight, min_retained_per_support,
                                 max_split_distance)
    metrics.quality_retained_weight_fraction >= min_retained_weight ||
        error("Cloud map retains only $(metrics.quality_retained_weight_fraction) of its weight")
    metrics.quality_retained_per_support >= min_retained_per_support ||
        error("Cloud map has only $(metrics.quality_retained_per_support) retained clouds per supported cell")
    metrics.quality_split_distance <= max_split_distance ||
        error("Cloud odd/even split distance $(metrics.quality_split_distance) exceeds $max_split_distance")
    return true
end

function sample_physical_tf(rng::AbstractRNG, family::Symbol, tier::Symbol;
                            n_clouds::Union{Nothing,Int}=nothing,
                            n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                            n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG,
                            nr::Int=DEFAULT_DISKWIND_NR,
                            nphi::Int=DEFAULT_DISKWIND_NPHI,
                            core_fraction::Real=CLOUD_CORE_FRACTION,
                            enforce_quality::Bool=true,
                            min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                            min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                            max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE,
                            support_fraction::Real=CLOUD_SUPPORT_FRACTION,
                            physical_antialias::Bool=true)
    family in (:diskwind, :cloud) || error("Physical family must be :diskwind or :cloud")
    _validate_quality_thresholds(min_retained_weight, min_retained_per_support,
                                 max_split_distance)
    rbar = rand(rng, Uniform(400.0, 1_800.0))
    desired_lag = _physical_tier_scale(rng, tier)
    rs_day = desired_lag / rbar
    cloud_count = _cloud_count(tier; n_clouds, n_clouds_short, n_clouds_long)
    model, params = _physical_model(rng, family, rbar;
                                    n_clouds=cloud_count, nr=nr, nphi=nphi,
                                    core_fraction=core_fraction)
    dt = TF_NATIVE_TAU[2] - TF_NATIVE_TAU[1]
    t_edges_days = vcat(TF_NATIVE_TAU[1] - dt / 2, TF_NATIVE_TAU .+ dt / 2)
    raw = BroadLineRegions.getΨ(model, velocity_edges_c(), t_edges_days ./ rs_day)
    if family == :cloud
        metrics = cloud_quality_metrics(model, raw, rs_day; support_fraction)
        quality_passed = metrics.quality_retained_weight_fraction >= min_retained_weight &&
                         metrics.quality_retained_per_support >= min_retained_per_support &&
                         metrics.quality_split_distance <= max_split_distance
        enforce_quality && validate_cloud_quality(metrics; min_retained_weight,
                                                  min_retained_per_support,
                                                  max_split_distance)
        params = merge(params, metrics, (quality_enforced=enforce_quality,
                                         quality_passed=quality_passed,))
    end
    antialias = physical_antialias ? _physical_antialias_settings(family, tier) :
                (velocity=0.0, lag=0.0)
    response = _antialias_physical_response(raw, TF_NATIVE_TAU;
        velocity_mixing=antialias.velocity, lag_mixing=antialias.lag)
    return _finalize_tf(response, TF_NATIVE_TAU, family, tier,
                        merge(params, (desired_lag=desired_lag, rs_day=rs_day,
                                       physical_antialias_version=
                                           physical_antialias ?
                                           PHYSICAL_ANTIALIAS_VERSION : "disabled",
                                       physical_antialias_velocity_mixing=
                                           antialias.velocity,
                                       physical_antialias_lag_mixing=antialias.lag)))
end

"""Combine two globally normalized responses into one physically linear hybrid map."""
function hybridize_tf(parent_a, parent_b, alpha::Real;
                      parent_a_id::Int, parent_b_id::Int)
    0.2 <= alpha <= 0.8 || error("Hybrid mixing weight must lie in [0.2,0.8]")
    parent_a_id != parent_b_id || error("A hybrid cannot use the same parent twice")
    parent_a.tier == parent_b.tier || error("Hybrid parents must share a lag tier")
    parent_a.tau_native == parent_b.tau_native ||
        error("Hybrid parents must share a native lag grid")
    raw = Float64(alpha) .* Float64.(parent_a.psi_response) .+
          (1 - Float64(alpha)) .* Float64.(parent_b.psi_response)
    params = (
        subtype="hybrid",
        parent_a_id,
        parent_b_id,
        parent_a_family=String(parent_a.family),
        parent_b_family=String(parent_b.family),
        parent_a_subtype=String(get(parent_a.params, :subtype, parent_a.family)),
        parent_b_subtype=String(get(parent_b.params, :subtype, parent_b.family)),
        alpha=Float64(alpha),
    )
    return _finalize_tf(raw, parent_a.tau_native, :hybrid, parent_a.tier, params)
end

"""
Create one deterministic partner and mixing weight per base map.

Partners are selected in a random cycle within each `(split, tier)` group, guaranteeing
that no parent crosses a data split, no map pairs with itself, and (for groups of at least
three) no unordered pair is repeated.
"""
function split_safe_hybrid_plan(base_draws, base_split; seed::Int=42)
    length(base_draws) == length(base_split) || error("Base draw/split length mismatch")
    split = Symbol.(base_split)
    all(in((:train, :validation, :test)), split) || error("Unknown base split")
    groups = Dict{Tuple{Symbol,Symbol},Vector{Int}}()
    for i in eachindex(base_draws)
        push!(get!(groups, (split[i], base_draws[i].tier), Int[]), i)
    end
    plan = Vector{Any}(undef, length(base_draws))
    for (group_index, key) in enumerate(sort(collect(keys(groups)); by=string))
        ids = copy(groups[key])
        length(ids) >= 3 || error("Hybrid group $key needs at least three base maps")
        rng = MersenneTwister(seed + 1_000_003 * group_index)
        shuffle!(rng, ids)
        for position in eachindex(ids)
            base_id = ids[position]
            partner_id = ids[mod1(position + 1, length(ids))]
            alpha = 0.2 + 0.6 * rand(rng, Beta(2, 2))
            plan[base_id] = (; base_id, partner_id, alpha,
                              split=key[1], tier=key[2])
        end
    end
    return plan
end

function _proportional_hybrid_counts(groups, requested::Int)
    requested >= 0 || error("Requested hybrid count must be nonnegative")
    keys_sorted = sort(collect(keys(groups)); by=string)
    capacities = Dict(key => length(groups[key]) for key in keys_sorted)
    total = sum(values(capacities))
    requested <= total || error("Requested $requested hybrids from only $total base maps")
    total == 0 && return Dict{eltype(keys_sorted),Int}()

    quotas = Dict(key => requested * capacities[key] / total for key in keys_sorted)
    counts = Dict(key => floor(Int, quotas[key]) for key in keys_sorted)
    remainder = requested - sum(values(counts))
    priority = sort(keys_sorted; by=key -> (-(quotas[key] - counts[key]), string(key)))
    for key in priority[1:remainder]
        counts[key] += 1
    end
    return counts
end

"""Select an exact, split-stratified subset of base maps to hybridize in each lag tier."""
function _hybrid_source_ids(base_draws, base_split; seed::Int=42,
                            n_hybrid_short::Int=count(draw -> draw.tier == :short,
                                                      base_draws),
                            n_hybrid_long::Int=count(draw -> draw.tier == :long,
                                                     base_draws))
    length(base_draws) == length(base_split) || error("Base draw/split length mismatch")
    normalized_split = Symbol.(base_split)
    all(in((:train, :validation, :test)), normalized_split) || error("Unknown base split")
    selected = Dict(:short => Int[], :long => Int[])
    for (tier_index, (tier, requested)) in
            enumerate(((:short, n_hybrid_short), (:long, n_hybrid_long)))
        groups = Dict{Symbol,Vector{Int}}()
        for i in eachindex(base_draws)
            base_draws[i].tier == tier || continue
            push!(get!(groups, normalized_split[i], Int[]), i)
        end
        counts = _proportional_hybrid_counts(groups, requested)
        for (split_index, key) in enumerate(sort(collect(keys(groups)); by=string))
            ids = copy(groups[key])
            rng = MersenneTwister(seed + 7_000_001 * tier_index +
                                  10_007 * split_index)
            shuffle!(rng, ids)
            append!(selected[tier], ids[1:counts[key]])
        end
        sort!(selected[tier])
        length(selected[tier]) == requested || error("Hybrid source selection failed")
    end
    return (; short=selected[:short], long=selected[:long])
end

"""Return originals plus an exact split-safe hybrid subset, ordered short then long."""
function build_hybridized_pool(base_draws, base_split; seed::Int=42,
                               n_hybrid_short::Int=count(draw -> draw.tier == :short,
                                                         base_draws),
                               n_hybrid_long::Int=count(draw -> draw.tier == :long,
                                                        base_draws))
    plan = split_safe_hybrid_plan(base_draws, base_split; seed)
    short_ids = findall(draw -> draw.tier == :short, base_draws)
    long_ids = findall(draw -> draw.tier == :long, base_draws)
    hybrid_ids = _hybrid_source_ids(base_draws, base_split; seed,
                                    n_hybrid_short, n_hybrid_long)
    draws = Any[]
    split = Symbol[]
    source_base_ids = Int[]
    partner_base_ids = Int[]
    mixing_weights = Float64[]
    for (ids, selected_ids) in ((short_ids, hybrid_ids.short),
                                (long_ids, hybrid_ids.long))
        append!(draws, base_draws[ids])
        append!(split, Symbol.(base_split[ids]))
        append!(source_base_ids, ids)
        append!(partner_base_ids, zeros(Int, length(ids)))
        append!(mixing_weights, ones(length(ids)))
        for base_id in selected_ids
            item = plan[base_id]
            push!(draws, hybridize_tf(
                base_draws[base_id], base_draws[item.partner_id], item.alpha;
                parent_a_id=base_id, parent_b_id=item.partner_id))
            push!(split, item.split)
            push!(source_base_ids, base_id)
            push!(partner_base_ids, item.partner_id)
            push!(mixing_weights, item.alpha)
        end
    end
    n_short = length(short_ids) + length(hybrid_ids.short)
    all(draw -> draw.tier == :short, draws[1:n_short]) ||
        error("Hybridized pool short-tier ordering failed")
    all(draw -> draw.tier == :long, draws[n_short+1:end]) ||
        error("Hybridized pool long-tier ordering failed")
    return (; draws, split, source_base_ids, partner_base_ids,
            mixing_weights, plan, hybrid_source_ids=hybrid_ids, n_short)
end

function sample_tf(rng::AbstractRNG, family::Symbol, tier::Symbol; max_attempts::Int=60,
                   parametric_subtype::Union{Nothing,Symbol}=nothing,
                   negative_lag::Bool=false, kwargs...)
    last_error = nothing
    for attempt in 1:max_attempts
        try
            draw = family == :parametric ? sample_parametric_tf(
                       rng, tier; subtype=parametric_subtype, negative_lag) :
                   sample_physical_tf(rng, family, tier; kwargs...)
            return merge(draw, (params=merge(draw.params, (sample_attempt=attempt,)),))
        catch err
            last_error = err
        end
    end
    error("Could not draw a valid $family/$tier response after $max_attempts attempts: $last_error")
end

function _pool_schedule(n_maps::Int, n_short::Int;
                        negative_fraction::Real=PARAMETRIC_NEGATIVE_FRACTION)
    0 <= n_short <= n_maps || error("n_short must lie in [0,n_maps]")
    0 <= negative_fraction <= 1 || error("negative_fraction must lie in [0,1]")
    schedule = NamedTuple[]
    parametric_rank = 0
    for i in 1:n_maps
        tier = i <= n_short ? :short : :long
        family = TF_FAMILIES[mod1(i, length(TF_FAMILIES))]
        subtype = if family == :parametric
            parametric_rank += 1
            PARAMETRIC_SUBTYPES[mod1(parametric_rank, length(PARAMETRIC_SUBTYPES))]
        else
            :none
        end
        push!(schedule, (; family, tier, parametric_subtype=subtype,
                          negative_lag=false))
    end
    parametric_ids = findall(item -> item.family == :parametric, schedule)
    eligible = filter(i -> schedule[i].tier == :short, parametric_ids)
    n_negative = min(length(eligible), round(Int, negative_fraction * length(parametric_ids)))
    if n_negative > 0
        positions = n_negative == 1 ? [cld(length(eligible), 2)] :
                    unique(round.(Int, range(1, length(eligible); length=n_negative)))
        length(positions) == n_negative || error("Could not distribute negative-lag schedule")
        for position in positions
            i = eligible[position]
            schedule[i] = merge(schedule[i], (negative_lag=true,))
        end
    end
    return schedule
end

function build_tf_pool(n_maps::Int; seed::Int=42, n_short::Int=round(Int, 2n_maps / 3),
                       n_clouds::Union{Nothing,Int}=nothing,
                       n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                       n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG,
                       nr::Int=DEFAULT_DISKWIND_NR,
                       nphi::Int=DEFAULT_DISKWIND_NPHI, max_attempts::Int=60,
                       core_fraction::Real=CLOUD_CORE_FRACTION,
                       enforce_quality::Bool=true,
                       min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                       min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                       max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE,
                       support_fraction::Real=CLOUD_SUPPORT_FRACTION)
    draws = Vector{Any}(undef, n_maps)
    for (i, item) in enumerate(_pool_schedule(n_maps, n_short))
        rng = MersenneTwister(seed + i * 104_729)
        draws[i] = sample_tf(
            rng, item.family, item.tier; max_attempts,
            parametric_subtype=item.parametric_subtype,
            negative_lag=item.negative_lag,
            n_clouds, n_clouds_short, n_clouds_long,
            nr, nphi, core_fraction, enforce_quality, min_retained_weight,
            min_retained_per_support, max_split_distance, support_fraction,
        )
    end
    return draws
end

function _part_contract(; seed::Int, n_maps::Int, n_short::Int,
                        n_clouds_short::Int, n_clouds_long::Int,
                        nr::Int, nphi::Int, max_attempts::Int,
                        core_fraction::Real, enforce_quality::Bool,
                        min_retained_weight::Real,
                        min_retained_per_support::Real,
                        max_split_distance::Real, support_fraction::Real,
                        negative_fraction::Real)
    0 <= core_fraction <= 1 || error("Cloud core fraction must lie in [0,1]")
    0 < support_fraction < 1 || error("Cloud support fraction must lie in (0,1)")
    _validate_quality_thresholds(min_retained_weight, min_retained_per_support,
                                 max_split_distance)
    return (
        schema_version="blr_tf_part_v5",
        seed=seed, n_maps=n_maps, n_short=n_short,
        native_tau_min=first(TF_NATIVE_TAU), native_tau_max=last(TF_NATIVE_TAU),
        parametric_subtypes=String.(PARAMETRIC_SUBTYPES),
        parametric_negative_fraction=Float64(negative_fraction),
        n_clouds_short=n_clouds_short, n_clouds_long=n_clouds_long,
        nr=nr, nphi=nphi, max_attempts=max_attempts,
        cloud_prior_version=CLOUD_PRIOR_VERSION,
        cloud_rng_version=CLOUD_RNG_VERSION,
        physical_antialias_version=PHYSICAL_ANTIALIAS_VERSION,
        physical_antialias_settings=_physical_antialias_contract_settings(),
        cloud_core_fraction=Float64(core_fraction),
        enforce_quality=enforce_quality,
        cloud_min_retained_weight=Float64(min_retained_weight),
        cloud_min_retained_per_support=Float64(min_retained_per_support),
        cloud_max_split_distance=Float64(max_split_distance),
        cloud_support_fraction=Float64(support_fraction),
    )
end

const _POOL_CONTRACT_KEYS = (
    :seed, :n_maps, :n_short, :native_tau_min, :native_tau_max,
    :parametric_subtypes, :parametric_negative_fraction,
    :n_clouds_short, :n_clouds_long, :nr, :nphi,
    :max_attempts, :cloud_prior_version, :cloud_rng_version,
    :physical_antialias_version, :physical_antialias_settings,
    :cloud_core_fraction, :enforce_quality,
    :cloud_min_retained_weight, :cloud_min_retained_per_support,
    :cloud_max_split_distance, :cloud_support_fraction,
)

function _write_tf(path::AbstractString, draw, index::Int; contract=nothing)
    partial = path * ".partial.$(getpid())"
    jldopen(partial, "w") do f
        f["index"] = index
        if !isnothing(contract)
            for key in keys(contract)
                f["contract/$(String(key))"] = getproperty(contract, key)
            end
        end
        for key in (:psi_target, :psi_response, :mean_profile, :tau_native, :family,
                    :tier, :tau99, :mass_fraction, :params)
            f[String(key)] = getproperty(draw, key)
        end
    end
    mv(partial, path; force=true)
    return path
end

function _validate_tf_part(path::AbstractString, index::Int, contract)
    jldopen(path, "r") do f
        Int(f["index"]) == index || error("TF part $path has the wrong global index")
        for key in keys(contract)
            storage_key = "contract/$(String(key))"
            haskey(f, storage_key) || error("TF part $path predates the resumable part contract")
            f[storage_key] == getproperty(contract, key) ||
                error("TF part $path has incompatible $key metadata")
        end
    end
    return true
end

"""Write a deterministic subset of global TF IDs as resumable part files."""
function write_tf_pool_parts(outpath::AbstractString, n_maps::Int,
                             indices::AbstractVector{<:Integer}; seed::Int=42,
                             n_short::Int=round(Int, 2n_maps / 3),
                             n_clouds::Union{Nothing,Int}=nothing,
                             n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                             n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG,
                             nr::Int=DEFAULT_DISKWIND_NR,
                             nphi::Int=DEFAULT_DISKWIND_NPHI, max_attempts::Int=60,
                             core_fraction::Real=CLOUD_CORE_FRACTION,
                             enforce_quality::Bool=true,
                             min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                             min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                             max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE,
                             support_fraction::Real=CLOUD_SUPPORT_FRACTION,
                             negative_fraction::Real=PARAMETRIC_NEGATIVE_FRACTION,
                             strict_resume::Bool=true)
    strict_resume || error("Non-strict TF resume is no longer supported")
    part_dir = outpath * ".parts"
    mkpath(part_dir)
    schedule = _pool_schedule(n_maps, n_short; negative_fraction)
    ids = Int.(indices)
    length(unique(ids)) == length(ids) || error("TF shard contains duplicate global IDs")
    all(id -> 1 <= id <= n_maps, ids) || error("TF shard IDs must lie in 1:$n_maps")
    counts = _cloud_counts(; n_clouds, n_clouds_short, n_clouds_long)
    contract = _part_contract(; seed=seed, n_maps=n_maps, n_short=n_short,
                              n_clouds_short=counts.short, n_clouds_long=counts.long,
                              nr, nphi, max_attempts, core_fraction, enforce_quality,
                              min_retained_weight, min_retained_per_support,
                              max_split_distance, support_fraction, negative_fraction)
    for i in ids
        part = joinpath(part_dir, "tf_$(lpad(i, 6, '0')).jld2")
        if isfile(part)
            _validate_tf_part(part, i, contract)
            continue
        end
        item = schedule[i]
        rng = MersenneTwister(seed + i * 104_729)
        draw = sample_tf(
            rng, item.family, item.tier; max_attempts,
            parametric_subtype=item.parametric_subtype,
            negative_lag=item.negative_lag,
            n_clouds_short=counts.short,
            n_clouds_long=counts.long, nr, nphi, core_fraction, enforce_quality,
            min_retained_weight, min_retained_per_support, max_split_distance,
            support_fraction,
        )
        _write_tf(part, draw, i; contract=contract)
    end
    return outpath
end

function _validate_tf_pool_header(outpath::AbstractString, contract)
    jldopen(outpath, "r") do f
        String(f["schema_version"]) == "blr_tf_pool_v5" ||
            error("TF pool $outpath has an incompatible schema")
        for key in _POOL_CONTRACT_KEYS
            haskey(f, String(key)) || error("TF pool $outpath is missing $key metadata")
            f[String(key)] == getproperty(contract, key) ||
                error("TF pool $outpath has incompatible $key metadata")
        end
    end
    return true
end

"""Verify all expected TF parts and merge them in global-ID order."""
function merge_tf_pool_parts(outpath::AbstractString, n_maps::Int; seed::Int=42,
                             n_short::Int=round(Int, 2n_maps / 3),
                             n_clouds::Union{Nothing,Int}=nothing,
                             n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                             n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG,
                             nr::Int=DEFAULT_DISKWIND_NR,
                             nphi::Int=DEFAULT_DISKWIND_NPHI, max_attempts::Int=60,
                             core_fraction::Real=CLOUD_CORE_FRACTION,
                             enforce_quality::Bool=true,
                             min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                             min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                             max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE,
                             support_fraction::Real=CLOUD_SUPPORT_FRACTION,
                             negative_fraction::Real=PARAMETRIC_NEGATIVE_FRACTION,
                             strict_resume::Bool=true)
    strict_resume || error("Non-strict TF resume is no longer supported")
    counts = _cloud_counts(; n_clouds, n_clouds_short, n_clouds_long)
    contract = _part_contract(; seed=seed, n_maps=n_maps, n_short=n_short,
                              n_clouds_short=counts.short, n_clouds_long=counts.long,
                              nr, nphi, max_attempts, core_fraction, enforce_quality,
                              min_retained_weight, min_retained_per_support,
                              max_split_distance, support_fraction, negative_fraction)
    if isfile(outpath)
        _validate_tf_pool_header(outpath, contract)
        return outpath
    end
    part_dir = outpath * ".parts"
    expected = [joinpath(part_dir, "tf_$(lpad(i, 6, '0')).jld2") for i in 1:n_maps]
    missing = findall(path -> !isfile(path), expected)
    isempty(missing) || error("Refusing incomplete TF merge: $(length(missing)) parts missing; first global ID $(first(missing))")
    for i in 1:n_maps
        _validate_tf_part(expected[i], i, contract)
    end

    partial = outpath * ".partial"
    rm(partial; force=true)
    jldopen(partial, "w") do f
        f["schema_version"] = "blr_tf_pool_v5"
        for key in _POOL_CONTRACT_KEYS
            f[String(key)] = getproperty(contract, key)
        end
        f["velocity_grid"] = velocity_grid()
        f["lag_grid"] = lag_grid()
        f["layout"] = "velocity_lag"
        for i in 1:n_maps
            jldopen(expected[i], "r") do pf
                prefix = "tf_pool/$i"
                for key in ("psi_target", "psi_response", "mean_profile", "tau_native",
                            "family", "tier", "tau99", "mass_fraction", "params")
                    f["$prefix/$key"] = pf[key]
                end
            end
        end
    end
    mv(partial, outpath; force=true)
    return outpath
end

function write_tf_pool(outpath::AbstractString, n_maps::Int; seed::Int=42,
                       n_short::Int=round(Int, 2n_maps / 3),
                       n_clouds::Union{Nothing,Int}=nothing,
                       n_clouds_short::Int=DEFAULT_N_CLOUDS_SHORT,
                       n_clouds_long::Int=DEFAULT_N_CLOUDS_LONG,
                       nr::Int=DEFAULT_DISKWIND_NR,
                       nphi::Int=DEFAULT_DISKWIND_NPHI, max_attempts::Int=60,
                       core_fraction::Real=CLOUD_CORE_FRACTION,
                       enforce_quality::Bool=true,
                       min_retained_weight::Real=CLOUD_MIN_RETAINED_WEIGHT,
                       min_retained_per_support::Real=CLOUD_MIN_RETAINED_PER_SUPPORT,
                       max_split_distance::Real=CLOUD_MAX_SPLIT_DISTANCE,
                       support_fraction::Real=CLOUD_SUPPORT_FRACTION,
                       negative_fraction::Real=PARAMETRIC_NEGATIVE_FRACTION)
    kwargs = (; seed, n_short, n_clouds, n_clouds_short, n_clouds_long, nr, nphi,
              max_attempts, core_fraction, enforce_quality, min_retained_weight,
              min_retained_per_support, max_split_distance, support_fraction,
              negative_fraction)
    write_tf_pool_parts(outpath, n_maps, collect(1:n_maps); kwargs...)
    return merge_tf_pool_parts(outpath, n_maps; kwargs...)
end

_file_sha256(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

_split_sha256(split) = bytes2hex(SHA.sha256(join(String.(split), '\n')))

function _read_pool_draws(path::AbstractString, n_maps::Int)
    return jldopen(path, "r") do f
        [(
            psi_target=Float32.(f["tf_pool/$i/psi_target"]),
            psi_response=Float32.(f["tf_pool/$i/psi_response"]),
            mean_profile=Float32.(f["tf_pool/$i/mean_profile"]),
            tau_native=Float64.(f["tf_pool/$i/tau_native"]),
            family=Symbol(f["tf_pool/$i/family"]),
            tier=Symbol(f["tf_pool/$i/tier"]),
            tau99=Float64(f["tf_pool/$i/tau99"]),
            mass_fraction=Float64(f["tf_pool/$i/mass_fraction"]),
            params=f["tf_pool/$i/params"],
        ) for i in 1:n_maps]
    end
end

"""Write the final original-plus-hybrid pool from a validated base pool and base split."""
function write_hybridized_pool(outpath::AbstractString,
                               base_pool_path::AbstractString, base_split;
                               seed::Int=42,
                               n_hybrid_short::Union{Nothing,Int}=nothing,
                               n_hybrid_long::Union{Nothing,Int}=nothing)
    isfile(base_pool_path) || error("Base TF pool does not exist: $base_pool_path")
    base_metadata = jldopen(base_pool_path, "r") do f
        String(f["schema_version"]) == "blr_tf_pool_v5" ||
            error("Hybridization requires a v5 base TF pool")
        (n_maps=Int(f["n_maps"]), n_short=Int(f["n_short"]),
         pool_seed=Int(f["seed"]))
    end
    length(base_split) == base_metadata.n_maps || error("Base split length mismatch")
    hybrid_short = isnothing(n_hybrid_short) ? base_metadata.n_short : n_hybrid_short
    hybrid_long = isnothing(n_hybrid_long) ?
        base_metadata.n_maps - base_metadata.n_short : n_hybrid_long
    normalized_split = Symbol.(base_split)
    split_hash = _split_sha256(normalized_split)
    base_hash = _file_sha256(base_pool_path)
    if isfile(outpath)
        jldopen(outpath, "r") do f
            String(f["schema_version"]) == "blr_tf_pool_hybrid_v3" ||
                error("Existing hybrid pool has an incompatible schema")
            Int(f["n_base_maps"]) == base_metadata.n_maps ||
                error("Existing hybrid pool has a different base-map count")
            Int(f["hybrid_seed"]) == seed ||
                error("Existing hybrid pool has a different hybrid seed")
            Int(f["n_hybrid_short"]) == hybrid_short ||
                error("Existing hybrid pool has a different short-tier hybrid count")
            Int(f["n_hybrid_long"]) == hybrid_long ||
                error("Existing hybrid pool has a different long-tier hybrid count")
            String(f["base_pool_sha256"]) == base_hash ||
                error("Existing hybrid pool uses a different base pool")
            String(f["base_split_sha256"]) == split_hash ||
                error("Existing hybrid pool uses a different base split")
        end
        return outpath
    end

    base_draws = _read_pool_draws(base_pool_path, base_metadata.n_maps)
    hybridized = build_hybridized_pool(base_draws, normalized_split; seed,
                                       n_hybrid_short=hybrid_short,
                                       n_hybrid_long=hybrid_long)
    length(hybridized.draws) == base_metadata.n_maps + hybrid_short + hybrid_long ||
        error("Hybrid pool has an unexpected final map count")
    partial = outpath * ".partial"
    rm(partial; force=true)
    jldopen(partial, "w") do f
        f["schema_version"] = "blr_tf_pool_hybrid_v3"
        f["seed"] = base_metadata.pool_seed
        f["hybrid_seed"] = seed
        f["n_maps"] = length(hybridized.draws)
        f["n_short"] = hybridized.n_short
        f["n_base_maps"] = base_metadata.n_maps
        f["n_base_short"] = base_metadata.n_short
        f["n_hybrid_maps"] = hybrid_short + hybrid_long
        f["n_hybrid_short"] = hybrid_short
        f["n_hybrid_long"] = hybrid_long
        f["base_pool_path"] = abspath(base_pool_path)
        f["base_pool_sha256"] = base_hash
        f["base_split_sha256"] = split_hash
        f["tf_split"] = String.(hybridized.split)
        f["source_base_ids"] = hybridized.source_base_ids
        f["partner_base_ids"] = hybridized.partner_base_ids
        f["mixing_weights"] = hybridized.mixing_weights
        f["velocity_grid"] = velocity_grid()
        f["lag_grid"] = lag_grid()
        f["native_lag_grid"] = TF_NATIVE_TAU
        f["layout"] = "velocity_lag"
        for (i, draw) in enumerate(hybridized.draws)
            prefix = "tf_pool/$i"
            for key in (:psi_target, :psi_response, :mean_profile, :tau_native,
                        :family, :tier, :tau99, :mass_fraction, :params)
                f["$prefix/$(String(key))"] = getproperty(draw, key)
            end
        end
    end
    mv(partial, outpath; force=true)
    return outpath
end

end # module
