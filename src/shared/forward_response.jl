module ForwardResponse

using DSP
using Interpolations
using Random
using Statistics

export FORWARD_RESPONSE_MODEL,
       RESPONSE_KAPPA_LOG10_SIGMA,
       RESPONSE_KAPPA_BOUNDS,
       RESPONSE_MIN_FLUX,
       sample_response_strength,
       fractional_flux_from_mag,
       resample_response_preserve_areas,
       convolve_fractional_response,
       render_additive_response_from_flux,
       render_additive_response_from_mag,
       render_additive_response_from_raw

const FORWARD_RESPONSE_MODEL = "additive_fractional_flux_v1"
const RESPONSE_KAPPA_LOG10_SIGMA = 0.3
const RESPONSE_KAPPA_BOUNDS = (0.25, 4.0)
const RESPONSE_MIN_FLUX = 0.05

"""
    sample_response_strength(rng) -> Float64

Draw the sample-level response efficiency shared by every band. The draw is
log-normal in base-10 space, with 0.3 dex scatter, and is clipped to the
declared dataset bounds.
"""
function sample_response_strength(rng::AbstractRNG=Random.GLOBAL_RNG)
    κ = 10.0^(RESPONSE_KAPPA_LOG10_SIGMA * randn(rng))
    return clamp(κ, RESPONSE_KAPPA_BOUNDS...)
end

"""
    fractional_flux_from_mag(driving_mag) -> Vector{Float64}

Convert magnitude fluctuations to a mean-one relative flux and subtract the
steady component. The result is the fractional driving perturbation δd used by
the linear response model.
"""
function fractional_flux_from_mag(driving_mag::AbstractVector{<:Real})
    driving_flux = 10.0 .^ (-0.4 .* Float64.(driving_mag))
    return fractional_flux_from_flux(driving_flux)
end

function fractional_flux_from_flux(driving_flux::AbstractVector{<:Real})
    flux = Float64.(driving_flux)
    all(isfinite, flux) || error("Driving flux contains non-finite values")
    all(>(0.0), flux) || error("Driving flux must be strictly positive")
    μ = mean(flux)
    μ > 0.0 || error("Driving flux mean must be positive")
    return flux ./ μ .- 1.0
end

"""
    resample_response_preserve_areas(τ_grid, Ψ, dt_days)

Interpolate a non-negative multi-band response onto a cadence-aligned lag grid.
Each interpolated column is rescaled to retain its original discrete sum, so
the u-reference-normalized inter-band areas survive a resolution change.
Returns `(lag_steps, Ψ_resampled)`.
"""
function resample_response_preserve_areas(
    τ_grid::AbstractVector{<:Real},
    Ψ::AbstractMatrix{<:Real},
    dt_days::Real,
)
    length(τ_grid) == size(Ψ, 1) || error("τ_grid and response length differ")
    length(τ_grid) >= 2 || error("At least two lag samples are required")
    size(Ψ, 2) >= 1 || error("At least one response band is required")
    dt_days > 0 || error("dt_days must be positive")

    τ = Float64.(τ_grid)
    issorted(τ) || error("τ_grid must be sorted")
    all(diff(τ) .> 0.0) || error("τ_grid values must be strictly increasing")

    lag_min = floor(Int, first(τ) / dt_days)
    lag_max = ceil(Int, last(τ) / dt_days)
    lag_steps = collect(lag_min:lag_max)
    τ_new = Float64.(lag_steps) .* dt_days
    Ψ_new = zeros(Float64, length(lag_steps), size(Ψ, 2))

    for b in axes(Ψ, 2)
        source = max.(Float64.(view(Ψ, :, b)), 0.0)
        source_area = sum(source)
        source_area > 0.0 || error("Response band $b has zero area")

        itp = LinearInterpolation(τ, source; extrapolation_bc=0.0)
        interpolated = max.(itp.(τ_new), 0.0)
        interpolated_area = sum(interpolated)
        interpolated_area > 0.0 || error("Response band $b vanished during resampling")
        Ψ_new[:, b] .= interpolated .* (source_area / interpolated_area)
    end

    return lag_steps, Ψ_new
end

"""
    convolve_fractional_response(δd, Ψ_resampled, lag_steps)

Evaluate `raw_b(t) = sum_τ Ψ_b(τ) δd(t-τ)` with zero extension outside the
available driving interval. Positive and negative lags use the same alignment.
"""
function convolve_fractional_response(
    δd::AbstractVector{<:Real},
    Ψ_resampled::AbstractMatrix{<:Real},
    lag_steps::AbstractVector{<:Integer},
)
    length(lag_steps) == size(Ψ_resampled, 1) ||
        error("lag_steps and response length differ")
    isempty(lag_steps) && error("lag_steps cannot be empty")
    all(diff(lag_steps) .== 1) || error("lag_steps must be contiguous")

    driver = Float64.(δd)
    n_t = length(driver)
    raw = zeros(Float64, n_t, size(Ψ_resampled, 2))
    lag_min = first(lag_steps)

    for b in axes(Ψ_resampled, 2)
        full = DSP.conv(driver, Float64.(view(Ψ_resampled, :, b)))
        for t in 1:n_t
            conv_idx = t - lag_min
            if 1 <= conv_idx <= length(full)
                raw[t, b] = full[conv_idx]
            end
        end
    end

    return raw
end

"""
    render_additive_response_from_raw(raw; kappa, min_flux=0.05, center=true)

Render `F_b = 1 + κ raw_b`. A single positivity cap is applied to κ using the
minimum over all times and bands, preserving every inter-band response ratio.
"""
function render_additive_response_from_raw(
    raw::AbstractMatrix{<:Real};
    kappa::Real,
    min_flux::Real=RESPONSE_MIN_FLUX,
    center::Bool=true,
)
    kappa > 0 || error("kappa must be positive")
    0.0 < min_flux < 1.0 || error("min_flux must lie between zero and one")
    raw_float = Float64.(raw)
    all(isfinite, raw_float) || error("Raw response contains non-finite values")

    min_raw = minimum(raw_float)
    positivity_cap = min_raw < 0.0 ? (1.0 - min_flux) / (-min_raw) : Inf
    κ_final = min(Float64(kappa), positivity_cap)
    flux = 1.0 .+ κ_final .* raw_float
    minimum(flux) >= min_flux - 10eps(Float64) ||
        error("Internal error: response positivity limit was not enforced")

    mag = -2.5 .* log10.(flux)
    if center
        mag .-= mean(mag, dims=1)
    end

    return (
        mag=mag,
        flux=flux,
        raw_response=raw_float,
        kappa_requested=Float64(kappa),
        kappa_final=κ_final,
        positivity_limited=κ_final < Float64(kappa) - 10eps(Float64),
        min_flux=minimum(flux),
    )
end

function render_additive_response_from_flux(
    driving_flux::AbstractVector{<:Real},
    Ψ::AbstractMatrix{<:Real},
    τ_grid::AbstractVector{<:Real};
    dt_days::Real,
    kappa::Real,
    min_flux::Real=RESPONSE_MIN_FLUX,
    center::Bool=true,
)
    δd = fractional_flux_from_flux(driving_flux)
    lag_steps, Ψ_resampled = resample_response_preserve_areas(τ_grid, Ψ, dt_days)
    raw = convolve_fractional_response(δd, Ψ_resampled, lag_steps)
    rendered = render_additive_response_from_raw(
        raw; kappa=kappa, min_flux=min_flux, center=center)
    return merge(rendered, (
        fractional_driver=δd,
        lag_steps=lag_steps,
        response_resampled=Ψ_resampled,
    ))
end

function render_additive_response_from_mag(
    driving_mag::AbstractVector{<:Real},
    Ψ::AbstractMatrix{<:Real},
    τ_grid::AbstractVector{<:Real};
    dt_days::Real,
    kappa::Real,
    min_flux::Real=RESPONSE_MIN_FLUX,
    center::Bool=true,
)
    driving_flux = 10.0 .^ (-0.4 .* Float64.(driving_mag))
    return render_additive_response_from_flux(
        driving_flux, Ψ, τ_grid;
        dt_days=dt_days, kappa=kappa, min_flux=min_flux, center=center)
end

end # module ForwardResponse
