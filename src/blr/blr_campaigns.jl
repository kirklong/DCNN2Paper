module BLRCampaigns

using Distributions
using Random
using Statistics

using ..BLRCommon

export CAMPAIGN_REGIMES, simulate_campaign, apply_line_errors,
       apply_continuum_errors, estimate_mean_profile, grid_observations,
       campaign_summary

const CAMPAIGN_REGIMES = (:dense_daily, :seasonal_weekly)

_loguniform(rng, lo, hi) = exp(rand(rng, Uniform(log(lo), log(hi))))

function _renewal_epochs(rng, lo::Float64, hi::Float64, median_gap::Float64;
                         sigma_log::Float64=0.25)
    hi <= lo && return Float64[]
    t = lo + rand(rng) * median_gap
    epochs = Float64[]
    while t <= hi
        push!(epochs, t)
        t += rand(rng, LogNormal(log(median_gap), sigma_log))
    end
    return epochs
end

function _weather_thin(rng, epochs, fraction)
    keep = rand(rng, length(epochs)) .>= fraction
    return sort(epochs[keep])
end

function _dense_epochs(rng, baseline, median_gap, weather_fraction)
    epochs = _renewal_epochs(rng, 0.0, baseline, median_gap)
    epochs = _weather_thin(rng, epochs, weather_fraction)
    n_outages = min(rand(rng, Poisson(0.5)), 2)
    outages = Tuple{Float64,Float64}[]
    for _ in 1:n_outages
        width = rand(rng, Uniform(3.0, 10.0))
        start = rand(rng, Uniform(0.0, max(0.0, baseline - width)))
        push!(outages, (start, start + width))
    end
    filter!(t -> all(!(a <= t <= b) for (a, b) in outages), epochs)
    return epochs, outages
end

function _seasonal_epochs(rng, baseline, median_gap, weather_fraction,
                          season_start, season_length)
    epochs = Float64[]
    year = 0
    while year * 365.25 <= baseline
        jitter_start = rand(rng, Uniform(-10.0, 10.0))
        jitter_length = rand(rng, Uniform(-10.0, 10.0))
        lo = max(0.0, year * 365.25 + season_start + jitter_start)
        hi = min(baseline, lo + season_length + jitter_length)
        append!(epochs, _renewal_epochs(rng, lo, hi, median_gap))
        year += 1
    end
    return _weather_thin(rng, sort(epochs), weather_fraction)
end

function _campaign_baseline(rng, regime::Symbol, tau99::Real)
    minimum_baseline = 3.0 * Float64(tau99)
    if regime == :dense_daily
        lo = max(120.0, minimum_baseline)
        lo <= 300.0 || error("tau99=$tau99 is incompatible with a dense campaign")
        return rand(rng, Uniform(lo, 300.0))
    elseif regime == :seasonal_weekly
        lo = max(2.0 * 365.25, minimum_baseline)
        hi = 3652.0
        lo <= hi || error("tau99=$tau99 is incompatible with the ten-year grid")
        return _loguniform(rng, lo, hi)
    end
    error("Unknown campaign regime $regime")
end

"""Draw one fully analytic campaign and its error hyperparameters."""
function simulate_campaign(rng::AbstractRNG, regime::Symbol, tau99::Real)
    regime in CAMPAIGN_REGIMES || error("Unknown campaign regime $regime")
    baseline = _campaign_baseline(rng, regime, tau99)

    if regime == :dense_daily
        spec_cadence = _loguniform(rng, 0.8, 1.5)
        cont_cadence = _loguniform(rng, 0.5, 1.2)
        spec_weather = rand(rng, Uniform(0.05, 0.15))
        cont_weather = rand(rng, Uniform(0.05, 0.15))
        spec_epochs, outages = _dense_epochs(rng, baseline, spec_cadence, spec_weather)
        cont_epochs, _ = _dense_epochs(rng, baseline, cont_cadence, cont_weather)
        season_start = NaN
        season_length = NaN
        line_snr = _loguniform(rng, 30.0, 100.0)
        cont_snr = _loguniform(rng, 50.0, 200.0)
        calibration_fraction = rand(rng, Uniform(0.005, 0.02))
    else
        spec_cadence = _loguniform(rng, 5.0, 10.0)
        cont_cadence = _loguniform(rng, 2.0, 7.0)
        spec_weather = rand(rng, Uniform(0.10, 0.25))
        cont_weather = rand(rng, Uniform(0.10, 0.25))
        season_length = rand(rng, Uniform(180.0, 280.0))
        season_start = rand(rng, Uniform(0.0, 365.25 - season_length))
        spec_epochs = _seasonal_epochs(rng, baseline, spec_cadence, spec_weather,
                                       season_start, season_length)
        cont_epochs = _seasonal_epochs(rng, baseline, cont_cadence, cont_weather,
                                       season_start, season_length)
        outages = Tuple{Float64,Float64}[]
        line_snr = _loguniform(rng, 15.0, 60.0)
        cont_snr = _loguniform(rng, 30.0, 100.0)
        calibration_fraction = rand(rng, Uniform(0.01, 0.05))
    end

    length(spec_epochs) >= 2 || error("Campaign produced too few spectra")
    length(cont_epochs) >= 2 || error("Campaign produced too few continuum epochs")
    return (
        regime=regime,
        baseline_days=baseline,
        spec_epochs=spec_epochs,
        cont_epochs=cont_epochs,
        spec_median_cadence=spec_cadence,
        cont_median_cadence=cont_cadence,
        spec_weather_fraction=spec_weather,
        cont_weather_fraction=cont_weather,
        season_start=season_start,
        season_length=season_length,
        outages=outages,
        line_core_snr=line_snr,
        continuum_snr=cont_snr,
        read_variance_fraction=rand(rng, Uniform(0.1, 0.5)),
        calibration_fraction=calibration_fraction,
        throughput_sigma_ln=0.25,
    )
end

function _line_noise_coefficients(mean_profile, campaign)
    peak = maximum(mean_profile)
    peak > 0 || error("Mean profile is empty")
    variance_at_peak = (peak / campaign.line_core_snr)^2
    read_variance = campaign.read_variance_fraction * variance_at_peak
    photon_coefficient = (1 - campaign.read_variance_fraction) * variance_at_peak / peak
    return read_variance, photon_coefficient
end

"""
Apply independent photon/read noise plus a per-spectrum calibration draw. `true_flux` is
`(epoch, velocity)` in integrated-line-normalized units.
"""
function apply_line_errors(rng::AbstractRNG, true_flux::AbstractMatrix,
                           mean_profile::AbstractVector, campaign)
    size(true_flux, 2) == N_V || error("Expected $N_V velocity channels")
    read_variance, photon_coefficient = _line_noise_coefficients(mean_profile, campaign)
    noisy = similar(Float64.(true_flux))
    reported_sigma = similar(noisy)
    independent_sigma = similar(noisy)
    calibration_draws = zeros(Float64, size(true_flux, 1))

    s = campaign.throughput_sigma_ln
    for e in axes(true_flux, 1)
        throughput = rand(rng, LogNormal(-0.5 * s^2, s))
        calibration_draws[e] = campaign.calibration_fraction * randn(rng)
        for v in axes(true_flux, 2)
            flux = Float64(true_flux[e, v])
            sigma_ind = throughput * sqrt(read_variance +
                                           photon_coefficient * max(flux, 0.0))
            independent_sigma[e, v] = sigma_ind
            noisy[e, v] = flux * (1 + calibration_draws[e]) + sigma_ind * randn(rng)
            reported_sigma[e, v] = hypot(sigma_ind,
                                          campaign.calibration_fraction * abs(flux))
        end
    end
    return (flux=noisy, sigma=reported_sigma, independent_sigma=independent_sigma,
            calibration_draws=calibration_draws)
end

function apply_continuum_errors(rng::AbstractRNG, true_flux::AbstractVector, campaign)
    noisy = similar(Float64.(true_flux))
    sigma = similar(noisy)
    calibration_fraction = 0.5 * campaign.calibration_fraction
    s = campaign.throughput_sigma_ln
    for e in eachindex(true_flux)
        throughput = rand(rng, LogNormal(-0.5 * s^2, s))
        independent = throughput * abs(true_flux[e]) / campaign.continuum_snr
        calibration = calibration_fraction * randn(rng)
        noisy[e] = true_flux[e] * (1 + calibration) + independent * randn(rng)
        sigma[e] = hypot(independent, calibration_fraction * abs(true_flux[e]))
    end
    return (flux=noisy, sigma=sigma)
end

function estimate_mean_profile(line_flux::AbstractMatrix, line_sigma::AbstractMatrix)
    size(line_flux) == size(line_sigma) || error("Flux and sigma shapes differ")
    profile = zeros(Float64, size(line_flux, 2))
    for v in axes(line_flux, 2)
        weights = @. 1 / max(line_sigma[:, v]^2, eps(Float64))
        profile[v] = sum(weights .* line_flux[:, v]) / sum(weights)
    end
    profile .= max.(profile, eps(Float64))
    profile ./= sum(profile)
    return profile
end

function _grid_matrix(epochs, values::AbstractMatrix, sigma::AbstractMatrix,
                      baseline_days::Real, g::BLRGrid; interpolate_short::Bool)
    length(epochs) == size(values, 1) == size(sigma, 1) ||
        error("Epoch and observation counts differ")
    size(values) == size(sigma) || error("Flux and sigma shapes differ")
    n_channels = size(values, 2)
    grid_values = zeros(Float32, g.nT, n_channels)
    grid_sigma = zeros(Float32, g.nT, n_channels)
    mask = zeros(Float32, g.nT)
    weighted_sum = zeros(Float64, g.nT, n_channels)
    weight_sum = zeros(Float64, g.nT, n_channels)

    for e in eachindex(epochs)
        idx = round(Int, Float64(epochs[e]) / g.dt) + 1
        1 <= idx <= g.nT || continue
        time_grid(g)[idx] <= baseline_days + 1e-8 || continue
        mask[idx] = 1
        for c in 1:n_channels
            w = 1 / max(Float64(sigma[e, c])^2, eps(Float64))
            weighted_sum[idx, c] += w * Float64(values[e, c])
            weight_sum[idx, c] += w
        end
    end
    for idx in findall(==(1f0), mask), c in 1:n_channels
        grid_values[idx, c] = weighted_sum[idx, c] / weight_sum[idx, c]
        grid_sigma[idx, c] = sqrt(1 / weight_sum[idx, c])
    end

    direct = findall(==(1f0), mask)
    if interpolate_short && length(direct) >= 2
        median_gap = median(diff(direct)) * g.dt
        max_gap = 3 * median_gap
        for pair in zip(direct[1:end-1], direct[2:end])
            left, right = pair
            gap = (right - left) * g.dt
            if right > left + 1 && gap <= max_gap + 1e-8
                for idx in left+1:right-1
                    fraction = (idx - left) / (right - left)
                    grid_values[idx, :] .= (1 - fraction) .* grid_values[left, :] .+
                                           fraction .* grid_values[right, :]
                end
            end
        end
    end

    window = campaign_window_mask(baseline_days, g)
    outside = window .== 0
    grid_values[outside, :] .= 0
    grid_sigma[outside, :] .= 0
    mask[outside] .= 0
    return grid_values, grid_sigma, mask
end

function grid_observations(epochs, values::AbstractVector, sigma::AbstractVector,
                           baseline_days::Real; g::BLRGrid=PAPER_GRID,
                           interpolate_short::Bool=true)
    v, s, mask = _grid_matrix(epochs, reshape(values, :, 1), reshape(sigma, :, 1),
                              baseline_days, g; interpolate_short=interpolate_short)
    return vec(v), vec(s), mask
end

function grid_observations(epochs, values::AbstractMatrix, sigma::AbstractMatrix,
                           baseline_days::Real; g::BLRGrid=PAPER_GRID,
                           interpolate_short::Bool=true)
    return _grid_matrix(epochs, values, sigma, baseline_days, g;
                        interpolate_short=interpolate_short)
end

function campaign_summary(campaign)
    spec_gaps = diff(campaign.spec_epochs)
    cont_gaps = diff(campaign.cont_epochs)
    return (
        regime=campaign.regime,
        baseline_days=campaign.baseline_days,
        n_spec=length(campaign.spec_epochs),
        n_cont=length(campaign.cont_epochs),
        spec_gap_median=median(spec_gaps),
        cont_gap_median=median(cont_gaps),
        spec_gap_p90=quantile(spec_gaps, 0.9),
        line_core_snr=campaign.line_core_snr,
        continuum_snr=campaign.continuum_snr,
    )
end

end # module
