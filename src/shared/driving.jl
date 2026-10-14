"""
Power-law PSD driving lightcurve models for AGN/Quasar variability simulation.

Based on methodology from:
- Fagin et al. (Quasar_ML): https://github.com/JFagin/Quasar_ML
- Yu et al. (EzTao): https://github.com/ywx649999311/EzTao
- MacLeod et al. (2010): https://iopscience.iop.org/article/10.1088/0004-637X/721/2/1014

This module implements driving lightcurve generation using:
1. Simple power-law PSD: P(ν) ∝ ν^(-α)
2. Broken/bending power-law PSD: P(ν) = ν^(-α_L) * (1 + (ν/ν_b)^(α_H - α_L))^(-1)
3. DRW (Damped Random Walk) via two methods:
   - Fourier method (Timmer & König 1995) - broken power-law with α_L=0, α_H=2
   - CARMA method (EzTao style) - exact GP covariance sampling
4. Physically-motivated DRW using MacLeod et al. (2010) scaling relations

## MacLeod et al. (2010) Scaling Relations

The module includes empirical scaling relations from MacLeod+2010 that connect
DRW variability parameters (τ, SF∞) to physical quasar properties:

    log(τ/days) = 2.4 + 0.17*log(λ_RF/4000Å) + 0.03*(M_i+23) + 0.21*log(M_BH/10^9 M☉)
    log(SF∞/mag) = -0.51 - 0.479*log(λ_RF/4000Å) + 0.131*(M_i+23) + 0.18*log(M_BH/10^9 M☉)

Key findings:
- τ ∝ M_BH^0.21: More massive BHs vary on longer timescales
- SF∞ ∝ M_BH^0.18 * L^(-0.33): Variability depends on mass and luminosity
- Shorter wavelengths show larger variability amplitude

Use `QuasarDRW` to generate lightcurves from physical parameters:
```julia
quasar = QuasarDRW(M_BH=1e8, M_i=-25.0, lambda_RF=4000.0, redshift=0.5)
times, lc = generate_quasar_drw_lightcurve(1000, 1.0, quasar)
```

## Method Comparison: Fourier vs CARMA/GP

### Fourier Method (Quasar_ML style)
- Generates time series from PSD using inverse FFT
- PSD_DRW(ν) = 1 / (1 + (ν/ν_b)²) where ν_b = 1/(2πτ)
- Pros: Fast, flexible for arbitrary PSDs, good for long time series
- Cons: Edge effects (mitigated by extra_time_factor), approximate

### CARMA/GP Method (EzTao style)  
- Uses exact Gaussian Process covariance structure
- DRW kernel: k(Δt) = σ² exp(-Δt/τ)
- PSD_DRW(f) = (2σ²/τ) / ((1/τ)² + (2πf)²)
- Pros: Exact statistics, proper covariance, works for irregular sampling
- Cons: O(N³) for dense covariance, O(N) with celerite trick

### Parameter Relationships
EzTao uses (amp=σ, τ) where:
- σ = RMS amplitude
- τ = characteristic/decorrelation timescale
- Driving amplitude β₀ = σ * √(2/τ)
- Break frequency: ν_b = 1/(2πτ)

Quasar_ML uses (log_nu_b, α_L, α_H_minus_L) where:
- DRW: α_L=0, α_H_minus_L=2
- ν_b = 10^(log_nu_b)
- τ = 1/(2π*ν_b)
"""

using FFTW
using Random
using Statistics
using LinearAlgebra
using Printf

export generate_powerlaw_lightcurve, generate_broken_powerlaw_lightcurve
export generate_drw_lightcurve, generate_drw_lightcurve_gp
export PowerLawPSD, BrokenPowerLawPSD, DRWPSD, DRW_CARMA
export QuasarDRW, macleod2010_tau, macleod2010_SF_inf
export generate_quasar_drw_lightcurve, estimate_MBH_from_Mi

#==============================================================================#
#                           PSD Model Structures
#==============================================================================#

"""
    PowerLawPSD

Simple power-law Power Spectral Density model: P(ν) ∝ ν^(-α)

# Fields
- `alpha::Float64`: Power-law slope (typically 1-3 for AGN)
"""
struct PowerLawPSD
    alpha::Float64
end

"""
    BrokenPowerLawPSD

Bending/broken power-law PSD model:
    P(ν) = ν^(-α_L) * (1 + (ν/ν_b)^(α_H - α_L))^(-1)

This smoothly transitions from slope α_L at low frequencies to slope α_H at high frequencies,
with the break occurring at frequency ν_b.

# Fields
- `alpha_L::Float64`: Low-frequency power-law slope
- `alpha_H::Float64`: High-frequency power-law slope  
- `nu_b::Float64`: Break frequency (in 1/days)
"""
struct BrokenPowerLawPSD
    alpha_L::Float64
    alpha_H::Float64
    nu_b::Float64
end

"""
    BrokenPowerLawPSD_from_log(alpha_L, alpha_H_minus_L, log_nu_b)

Convenience constructor using log break frequency and slope difference.

# Arguments
- `alpha_L`: Low-frequency slope
- `alpha_H_minus_L`: Difference between high and low frequency slopes (α_H - α_L)
- `log_nu_b`: Log10 of break frequency
"""
function BrokenPowerLawPSD_from_log(alpha_L::Float64, alpha_H_minus_L::Float64, log_nu_b::Float64)
    alpha_H = alpha_L + alpha_H_minus_L
    nu_b = 10.0^log_nu_b
    return BrokenPowerLawPSD(alpha_L, alpha_H, nu_b)
end

"""
    DRWPSD(tau)

Create a DRW (Damped Random Walk) PSD model as a special case of broken power-law.
DRW has P(ν) ∝ 1/(1 + (2πντ)²), equivalent to α_L=0, α_H=2.

# Arguments
- `tau::Float64`: Characteristic timescale in days
"""
function DRWPSD(tau::Float64)
    nu_b = 1.0 / (2π * tau)
    return BrokenPowerLawPSD(0.0, 2.0, nu_b)
end

"""
    DRW_CARMA

DRW model in CARMA/EzTao parameterization.

The DRW (CARMA(1,0)) process is defined by:
    dx + α₁*x*dt = β₀*dW

With covariance kernel:
    k(Δt) = σ² * exp(-Δt/τ)

And PSD:
    P(f) = (2σ²/τ) / ((1/τ)² + (2πf)²)

# Fields
- `amp::Float64`: RMS amplitude (σ)
- `tau::Float64`: Characteristic/decorrelation timescale in days
"""
struct DRW_CARMA
    amp::Float64   # RMS amplitude σ
    tau::Float64   # Characteristic timescale
end

"""
    DRW_CARMA(; amp, tau)

Construct DRW_CARMA with keyword arguments.
"""
DRW_CARMA(; amp::Float64, tau::Float64) = DRW_CARMA(amp, tau)

"""
    get_perturb_amp(drw::DRW_CARMA)

Get the driving/perturbation amplitude β₀ = σ * √(2/τ)
"""
function get_perturb_amp(drw::DRW_CARMA)
    return drw.amp * sqrt(2.0 / drw.tau)
end

"""
    get_break_frequency(drw::DRW_CARMA)

Get the break frequency ν_b = 1/(2πτ)
"""
function get_break_frequency(drw::DRW_CARMA)
    return 1.0 / (2π * drw.tau)
end

"""
    drw_covariance(drw::DRW_CARMA, dt)

Compute DRW covariance: k(Δt) = σ² * exp(-|Δt|/τ)
"""
function drw_covariance(drw::DRW_CARMA, dt::Real)
    return drw.amp^2 * exp(-abs(dt) / drw.tau)
end

"""
    drw_psd_carma(drw::DRW_CARMA, f)

Compute DRW PSD in EzTao/CARMA form:
    P(f) = (2σ²/τ) / ((1/τ)² + (2πf)²)
         = σ² / (α₀² + (2πf)²) * 2α₀

where α₀ = 1/τ
"""
function drw_psd_carma(drw::DRW_CARMA, f::Real)
    α₀ = 1.0 / drw.tau
    σ² = drw.amp^2
    return (2.0 * σ² * α₀) / (α₀^2 + (2π * f)^2)
end

function drw_psd_carma(drw::DRW_CARMA, frequencies::AbstractVector{<:Real})
    return [drw_psd_carma(drw, f) for f in frequencies]
end

#==============================================================================#
#                           PSD Evaluation
#==============================================================================#

"""
    evaluate_psd(psd::PowerLawPSD, frequencies)

Evaluate simple power-law PSD at given frequencies.
"""
function evaluate_psd(psd::PowerLawPSD, frequencies::AbstractVector{<:Real})
    return frequencies .^ (-psd.alpha)
end

"""
    evaluate_psd(psd::BrokenPowerLawPSD, frequencies)

Evaluate broken power-law PSD at given frequencies.
    P(ν) = ν^(-α_L) * (1 + (ν/ν_b)^(α_H - α_L))^(-1)
"""
function evaluate_psd(psd::BrokenPowerLawPSD, frequencies::AbstractVector{<:Real})
    α_L = psd.alpha_L
    α_H = psd.alpha_H
    ν_b = psd.nu_b
    
    return (frequencies .^ (-α_L)) .* (1.0 .+ (frequencies ./ ν_b) .^ (α_H - α_L)) .^ (-1)
end

#==============================================================================#
#                     Core Lightcurve Generation
#==============================================================================#

"""
    generate_lightcurve_from_psd(psd_model, N, dt; 
                                  mean_mag=0.0, std_mag=1.0, 
                                  extra_time_factor=8, rng=Random.GLOBAL_RNG)

Generate a lightcurve time series from a given PSD model using the Timmer & König (1995) method.

# Algorithm
1. Generate frequencies from 1/T to Nyquist frequency (1/(2*dt))
2. Evaluate PSD at each frequency
3. Generate random phases uniformly in [0, 2π]
4. Construct Fourier transform: F(ν) = √(PSD(ν)) * exp(i*φ)
5. Ensure Hermitian symmetry for real output
6. Inverse FFT to obtain time series
7. Normalize to desired mean and standard deviation

# Arguments
- `psd_model`: PSD model (PowerLawPSD or BrokenPowerLawPSD)
- `N::Int`: Number of time points in output lightcurve
- `dt::Float64`: Time step in days

# Keyword Arguments
- `mean_mag::Float64=0.0`: Mean magnitude of output lightcurve
- `std_mag::Float64=1.0`: Standard deviation of output lightcurve  
- `extra_time_factor::Int=8`: Factor to extend time series (reduces edge effects and periodicity)
- `rng::AbstractRNG`: Random number generator

# Returns
- `times::Vector{Float64}`: Time array in days
- `lightcurve::Vector{Float64}`: Lightcurve values (magnitude or flux)
"""
function generate_lightcurve_from_psd(psd_model, N::Int, dt::Float64;
                                       mean_mag::Float64=0.0, 
                                       std_mag::Float64=1.0,
                                       extra_time_factor::Int=8,
                                       rng::AbstractRNG=Random.GLOBAL_RNG)
    
    # Extended duration to avoid periodicity artifacts
    N_extended = extra_time_factor * N
    duration = N_extended * dt
    
    # Frequency array: from 1/duration to Nyquist frequency
    n_freq = div(N_extended, 2) + 1
    frequencies = collect(range(1.0/duration, 1.0/(2.0*dt), length=n_freq))
    
    # Evaluate PSD at each frequency
    psd_values = evaluate_psd(psd_model, frequencies)
    
    # Generate random phases uniformly in [0, 2π]
    phases = 2π * rand(rng, n_freq)
    
    # Construct complex Fourier amplitudes: √(PSD) * exp(i*φ)
    fourier_amplitudes = sqrt.(psd_values) .* exp.(im .* phases)
    
    # Create full Fourier transform with Hermitian symmetry for real output
    # F(-ν) = F(ν)* for real time series
    if iseven(N_extended)
        # For even N: [f1, f2, ..., f_{N/2}, f_{N/2-1}*, ..., f2*, f1*]
        fourier_full = vcat(fourier_amplitudes, conj.(fourier_amplitudes[end-1:-1:2]))
    else
        # For odd N: [f1, f2, ..., f_{(N-1)/2}, f_{(N-1)/2}*, ..., f2*, f1*]  
        fourier_full = vcat(fourier_amplitudes, conj.(fourier_amplitudes[end:-1:2]))
    end
    
    # Inverse FFT to get time series (take real part, imaginary should be ~0)
    timeseries_extended = real.(ifft(fourier_full))
    
    # Normalize to zero mean and unit variance first
    timeseries_extended = (timeseries_extended .- mean(timeseries_extended)) ./ std(timeseries_extended)
    
    # Scale to desired mean and standard deviation
    timeseries_extended = timeseries_extended .* std_mag .+ mean_mag
    
    # Extract the portion we need (avoid edge effects)
    start_idx = div((extra_time_factor - 1) * N, 2) + 1
    timeseries = timeseries_extended[start_idx:start_idx+N-1]
    
    # Generate time array
    times = collect(range(0.0, step=dt, length=N))
    
    return times, timeseries
end

#==============================================================================#
#                     Convenience Functions
#==============================================================================#

"""
    generate_powerlaw_lightcurve(N, dt[, alpha]; kwargs...)

Generate a lightcurve with simple power-law PSD: P(ν) ∝ ν^(-α)

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days
- `alpha::Float64`: Power-law slope (default: 2.0, typical for AGN variability)

# Keyword Arguments
See `generate_lightcurve_from_psd` for additional keyword arguments.

# Example
```julia
times, lc = generate_powerlaw_lightcurve(1000, 1.0; mean_mag=20.0, std_mag=0.1)  # Uses α=2
times, lc = generate_powerlaw_lightcurve(1000, 1.0, 2.5; mean_mag=20.0, std_mag=0.1)  # Custom α
```
"""
function generate_powerlaw_lightcurve(N::Int, dt::Float64, alpha::Float64=2.0; kwargs...)
    psd = PowerLawPSD(alpha)
    return generate_lightcurve_from_psd(psd, N, dt; kwargs...)
end

"""
    generate_broken_powerlaw_lightcurve(N, dt, alpha_L, alpha_H, nu_b; kwargs...)

Generate a lightcurve with broken power-law PSD:
    P(ν) = ν^(-α_L) * (1 + (ν/ν_b)^(α_H - α_L))^(-1)

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days
- `alpha_L::Float64`: Low-frequency power-law slope
- `alpha_H::Float64`: High-frequency power-law slope
- `nu_b::Float64`: Break frequency in 1/days

# Keyword Arguments
See `generate_lightcurve_from_psd` for additional keyword arguments.

# Example
```julia
# Typical AGN parameters
times, lc = generate_broken_powerlaw_lightcurve(
    1000, 1.0, 1.0, 3.0, 0.01;
    mean_mag=20.0, std_mag=0.2
)
```
"""
function generate_broken_powerlaw_lightcurve(N::Int, dt::Float64, 
                                              alpha_L::Float64, alpha_H::Float64, nu_b::Float64; 
                                              kwargs...)
    psd = BrokenPowerLawPSD(alpha_L, alpha_H, nu_b)
    return generate_lightcurve_from_psd(psd, N, dt; kwargs...)
end

"""
    generate_broken_powerlaw_lightcurve(N, dt, alpha_L, alpha_H_minus_L, log_nu_b; kwargs...)

Alternative signature using log break frequency and slope difference (matches Quasar_ML convention).

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days  
- `alpha_L::Float64`: Low-frequency power-law slope
- `alpha_H_minus_L::Float64`: Difference α_H - α_L
- `log_nu_b::Float64`: Log10 of break frequency

# Example
```julia
# Using Quasar_ML style parameters
times, lc = generate_broken_powerlaw_lightcurve(
    1000, 1.0, 1.0, 2.0, -2.0;  # alpha_L=1, alpha_H=3, nu_b=0.01
    mean_mag=20.0, std_mag=0.2
)
```
"""
function generate_broken_powerlaw_lightcurve_log(N::Int, dt::Float64,
                                                  alpha_L::Float64, alpha_H_minus_L::Float64, 
                                                  log_nu_b::Float64; kwargs...)
    psd = BrokenPowerLawPSD(alpha_L, alpha_H_minus_L, log_nu_b)
    return generate_lightcurve_from_psd(psd, N, dt; kwargs...)
end

"""
    generate_drw_lightcurve(N, dt, tau; kwargs...)

Generate a Damped Random Walk (DRW) lightcurve.

DRW is a special case of broken power-law with α_L=0 and α_H=2:
    P(ν) = 1 / (1 + (2πντ)²)

This is the classic CAR(1) / Ornstein-Uhlenbeck process commonly used for AGN variability.

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days
- `tau::Float64`: Characteristic/damping timescale in days

# Keyword Arguments
See `generate_lightcurve_from_psd` for additional keyword arguments.

# Example
```julia
# DRW with 100-day timescale
times, lc = generate_drw_lightcurve(1000, 1.0, 100.0; mean_mag=20.0, std_mag=0.1)
```
"""
function generate_drw_lightcurve(N::Int, dt::Float64, tau::Float64; kwargs...)
    psd = DRWPSD(tau)
    return generate_lightcurve_from_psd(psd, N, dt; kwargs...)
end

#==============================================================================#
#                     Variability Generation (Quasar_ML Style)
#==============================================================================#

"""
    generate_variability(N, dt; mean_mag=0.0, std_mag=1.0, 
                         log_nu_b=-2.0, alpha_L=1.0, alpha_H_minus_L=2.0,
                         redshift=0.0, extra_time_factor=8, rng=Random.GLOBAL_RNG)

Generate driving variability from a bending broken power-law PSD.
This function signature matches the Quasar_ML implementation.

# Arguments
- `N::Int`: Number of time steps in the driving signal
- `dt::Float64`: Time step in days

# Keyword Arguments
- `mean_mag::Float64=0.0`: Mean magnitude of the driving signal
- `std_mag::Float64=1.0`: Standard deviation of the driving signal
- `log_nu_b::Float64=-2.0`: Log10 of rest-frame break frequency in 1/days
- `alpha_L::Float64=1.0`: Low-frequency power-law slope
- `alpha_H_minus_L::Float64=2.0`: Difference α_H - α_L
- `redshift::Float64=0.0`: Redshift (dilates observed timescales)
- `extra_time_factor::Int=8`: Factor to extend time series
- `rng::AbstractRNG`: Random number generator

# Returns
- `timeseries::Vector{Float64}`: Generated lightcurve values

# Notes
The break frequency is converted from rest-frame to observed frame:
    ν_b_obs = ν_b_rest / (1 + z)

Time dilation is also applied:
    dt_obs = dt * (1 + z)
"""
function generate_variability(N::Int, dt::Float64;
                               mean_mag::Float64=0.0,
                               std_mag::Float64=1.0,
                               log_nu_b::Float64=-2.0,
                               alpha_L::Float64=1.0,
                               alpha_H_minus_L::Float64=2.0,
                               redshift::Float64=0.0,
                               extra_time_factor::Int=8,
                               rng::AbstractRNG=Random.GLOBAL_RNG)
    
    # Get α_H from the difference
    alpha_H = alpha_L + alpha_H_minus_L
    
    # Rest-frame break frequency
    nu_b_rest = 10.0^log_nu_b
    
    # Apply redshift: observed break frequency
    nu_b = nu_b_rest / (1.0 + redshift)
    
    # Apply time dilation to timestep
    dt_dilated = dt * (1.0 + redshift)
    
    # Extended duration to avoid periodicity
    N_extended = extra_time_factor * N
    duration = N_extended * dt_dilated
    
    # Frequency array
    n_freq = div(N_extended, 2) + 1
    frequencies = collect(range(1.0/duration, 1.0/(2.0*dt_dilated), length=n_freq))
    
    # Broken power-law PSD
    psd_values = (frequencies .^ (-alpha_L)) .* 
                  (1.0 .+ (frequencies ./ nu_b) .^ (alpha_H - alpha_L)) .^ (-1)
    
    # Random phases
    phases = 2π * rand(rng, n_freq)
    
    # Complex Fourier amplitudes
    fourier_amplitudes = sqrt.(psd_values) .* exp.(im .* phases)
    
    # Hermitian symmetry for real output
    fourier_full = vcat(fourier_amplitudes, conj.(fourier_amplitudes[end-1:-1:2]))
    
    # IFFT
    timeseries = real.(ifft(fourier_full))
    
    # Normalize
    timeseries = (timeseries .- mean(timeseries)) ./ std(timeseries)
    timeseries = timeseries .* std_mag .+ mean_mag
    
    # Extract desired portion
    return timeseries[1:N]
end

#==============================================================================#
#                     Utility Functions
#==============================================================================#

"""
    mag_to_flux(mag; zeropoint=0.0)

Convert magnitude to flux.
"""
function mag_to_flux(mag; zeropoint::Float64=0.0)
    return 10.0^(-(mag - zeropoint) / 2.5)
end

"""
    flux_to_mag(flux; zeropoint=0.0)

Convert flux to magnitude.
"""
function flux_to_mag(flux; zeropoint::Float64=0.0)
    return -2.5 * log10(flux) + zeropoint
end

"""
    compute_psd(times, flux; method=:periodogram)

Compute the power spectral density of a lightcurve for validation.

# Arguments
- `times::Vector{Float64}`: Time array
- `flux::Vector{Float64}`: Flux/magnitude array
- `method::Symbol`: PSD estimation method (:periodogram or :welch)

# Returns
- `frequencies::Vector{Float64}`: Frequency array
- `psd::Vector{Float64}`: PSD values
"""
function compute_psd(times::Vector{Float64}, flux::Vector{Float64}; 
                     method::Symbol=:periodogram)
    N = length(flux)
    dt = times[2] - times[1]
    
    # Zero-mean the signal
    flux_centered = flux .- mean(flux)
    
    # Compute FFT
    fft_result = fft(flux_centered)
    
    # Power spectrum (normalized)
    psd = abs2.(fft_result) ./ N
    
    # Frequencies
    frequencies = fftfreq(N, 1.0/dt)
    
    # Return only positive frequencies
    pos_idx = frequencies .> 0
    return frequencies[pos_idx], psd[pos_idx]
end

"""
    fftfreq(n, d)

Generate FFT frequency array (similar to numpy.fft.fftfreq).
"""
function fftfreq(n::Int, d::Float64)
    if iseven(n)
        return vcat(collect(0:n÷2-1), collect(-n÷2:-1)) ./ (n * d)
    else
        return vcat(collect(0:(n-1)÷2), collect(-(n-1)÷2:-1)) ./ (n * d)
    end
end

#==============================================================================#
#                  GP-Based DRW Generation (EzTao Style)
#==============================================================================#

"""
    generate_drw_lightcurve_gp(N, dt, drw::DRW_CARMA; 
                                mean_val=0.0, rng=Random.GLOBAL_RNG)

Generate a DRW lightcurve using exact Gaussian Process sampling (EzTao/CARMA style).

This method builds the full covariance matrix and uses Cholesky decomposition
to sample from the multivariate normal distribution. This gives exact DRW
statistics but scales as O(N³) for dense sampling.

# Algorithm
1. Build covariance matrix: K[i,j] = σ² * exp(-|t_i - t_j|/τ)
2. Compute Cholesky decomposition: K = L * L'
3. Sample: y = mean + L * z, where z ~ N(0, I)

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days
- `drw::DRW_CARMA`: DRW model parameters

# Keyword Arguments  
- `mean_val::Float64=0.0`: Mean value of the lightcurve
- `rng::AbstractRNG`: Random number generator

# Returns
- `times::Vector{Float64}`: Time array
- `lightcurve::Vector{Float64}`: Generated lightcurve

# Example
```julia
drw = DRW_CARMA(amp=0.2, tau=100.0)
times, lc = generate_drw_lightcurve_gp(1000, 1.0, drw)
```
"""
function generate_drw_lightcurve_gp(N::Int, dt::Float64, drw::DRW_CARMA;
                                     mean_val::Float64=0.0,
                                     rng::AbstractRNG=Random.GLOBAL_RNG)
    # Generate time array
    times = collect(range(0.0, step=dt, length=N))
    
    # Build covariance matrix
    K = zeros(N, N)
    for i in 1:N
        for j in 1:N
            K[i, j] = drw_covariance(drw, times[i] - times[j])
        end
    end
    
    # Add small jitter for numerical stability
    K += 1e-10 * I
    
    # Cholesky decomposition
    L = cholesky(Symmetric(K)).L
    
    # Sample from multivariate normal
    z = randn(rng, N)
    lightcurve = mean_val .+ L * z
    
    return times, lightcurve
end

"""
    generate_drw_lightcurve_gp(times::Vector{Float64}, drw::DRW_CARMA;
                                mean_val=0.0, rng=Random.GLOBAL_RNG)

Generate DRW lightcurve at arbitrary (possibly irregular) time stamps.

This is the key advantage of the GP method - it works for any sampling pattern.

# Arguments
- `times::Vector{Float64}`: Time stamps (in days)
- `drw::DRW_CARMA`: DRW model parameters

# Returns
- `lightcurve::Vector{Float64}`: Generated lightcurve values
"""
function generate_drw_lightcurve_gp(times::Vector{Float64}, drw::DRW_CARMA;
                                     mean_val::Float64=0.0,
                                     rng::AbstractRNG=Random.GLOBAL_RNG)
    N = length(times)
    
    # Build covariance matrix
    K = zeros(N, N)
    for i in 1:N
        for j in 1:N
            K[i, j] = drw_covariance(drw, times[i] - times[j])
        end
    end
    
    # Add small jitter for numerical stability
    K += 1e-10 * I
    
    # Cholesky decomposition
    L = cholesky(Symmetric(K)).L
    
    # Sample from multivariate normal
    z = randn(rng, N)
    lightcurve = mean_val .+ L * z
    
    return lightcurve
end

"""
    generate_drw_lightcurve_gp(N, dt, amp, tau; kwargs...)

Convenience function with separate amplitude and timescale arguments.
"""
function generate_drw_lightcurve_gp(N::Int, dt::Float64, amp::Float64, tau::Float64; kwargs...)
    drw = DRW_CARMA(amp, tau)
    return generate_drw_lightcurve_gp(N, dt, drw; kwargs...)
end

#==============================================================================#
#                     Welch PSD Estimation
#==============================================================================#

"""
    welch_psd(times, flux; nperseg=nothing, noverlap=nothing)

Estimate PSD using Welch's method (averaged periodograms).

# Arguments
- `times::Vector{Float64}`: Time array (must be uniformly sampled)
- `flux::Vector{Float64}`: Signal values

# Keyword Arguments
- `nperseg::Int`: Length of each segment (default: N÷4)
- `noverlap::Int`: Overlap between segments (default: nperseg÷2)

# Returns
- `frequencies::Vector{Float64}`: Frequency array
- `psd::Vector{Float64}`: Averaged PSD estimate
"""
function welch_psd(times::Vector{Float64}, flux::Vector{Float64};
                   nperseg::Union{Int, Nothing}=nothing,
                   noverlap::Union{Int, Nothing}=nothing)
    N = length(flux)
    dt = times[2] - times[1]
    
    # Default segment length
    if nperseg === nothing
        nperseg = min(256, N ÷ 4)
    end
    
    # Default overlap
    if noverlap === nothing
        noverlap = nperseg ÷ 2
    end
    
    step = nperseg - noverlap
    n_segments = (N - nperseg) ÷ step + 1
    
    # Hann window
    window = 0.5 .* (1.0 .- cos.(2π .* (0:nperseg-1) ./ nperseg))
    window_sum_sq = sum(window.^2)
    
    # Frequency array
    freqs = collect(range(0.0, 1.0/(2.0*dt), length=nperseg÷2+1))
    
    # Average periodograms
    psd_sum = zeros(nperseg÷2 + 1)
    
    for i in 1:n_segments
        start_idx = (i-1) * step + 1
        segment = flux[start_idx:start_idx+nperseg-1]
        segment = (segment .- mean(segment)) .* window
        
        fft_seg = fft(segment)
        psd_seg = abs2.(fft_seg[1:nperseg÷2+1])
        psd_sum .+= psd_seg
    end
    
    # Normalize: PSD = |FFT|² * dt / (n_segments * S₂)
    # This gives PSD in units of [signal²/Hz] such that ∫PSD df = variance
    psd = psd_sum .* dt ./ (n_segments * window_sum_sq)
    psd[2:end-1] .*= 2  # Account for one-sided spectrum
    
    return freqs[2:end], psd[2:end]  # Exclude DC component
end

#==============================================================================#
#           MacLeod et al. (2010) Physical Parameter Scaling Relations
#==============================================================================#

"""
MacLeod et al. (2010) empirical scaling relations for DRW parameters.

Reference: MacLeod et al. 2010, ApJ, 721, 1014
"Modeling the Time Variability of SDSS Stripe 82 Quasars as a Damped Random Walk"
https://iopscience.iop.org/article/10.1088/0004-637X/721/2/1014

The paper provides empirical relations (Equation 7, Table 1) linking DRW variability 
parameters (τ and SF∞) to physical quasar properties:
- M_BH: Black hole mass
- M_i: Absolute i-band magnitude  
- λ_RF: Rest-frame wavelength
- z: Redshift

Key findings:
- τ ∝ M_BH^0.21: More massive BHs vary on longer timescales
- SF∞ ∝ M_BH^0.18: More massive BHs have larger asymptotic variability
- SF∞ ∝ L^(-0.33): More luminous quasars are less variable
- Both τ and SF∞ depend on rest-frame wavelength
- No significant dependence on redshift (after correcting for other parameters)

The scaling relations are (with E≡0, accounting for 0.2 dex M_BH uncertainty):

For SF∞ (long-term structure function, in mag):
    log(SF∞) = A + B*log(λ_RF/4000Å) + C*(M_i+23) + D*log(M_BH/10^9 M☉)
    where A=-0.51, B=-0.479, C=0.131, D=0.18

For τ (characteristic timescale, in days):
    log(τ) = A + B*log(λ_RF/4000Å) + C*(M_i+23) + D*log(M_BH/10^9 M☉)
    where A=2.4, B=0.17, C=0.03, D=0.21

Note: SF∞ is the asymptotic structure function value, related to σ (DRW amplitude) by:
    SF∞ = σ * √2
"""

# MacLeod+2010 Table 1 coefficients (fifth and tenth rows, with E≡0)
# Accounting for ~0.2 dex uncertainty in black hole mass estimates
const MACLEOD2010_SF_COEFFS = (
    A = -0.51,    # Normalization
    B = -0.479,   # Wavelength dependence: log(λ_RF/4000Å)
    C = 0.131,    # Luminosity dependence: (M_i + 23)
    D = 0.18      # Black hole mass dependence: log(M_BH/10^9 M☉)
)

const MACLEOD2010_TAU_COEFFS = (
    A = 2.4,      # Normalization (gives τ ≈ 250 days at reference values)
    B = 0.17,     # Wavelength dependence: log(λ_RF/4000Å)
    C = 0.03,     # Luminosity dependence: essentially zero
    D = 0.21      # Black hole mass dependence: log(M_BH/10^9 M☉)
)

# Reference values used in MacLeod+2010 normalization
const MACLEOD2010_REF_WAVELENGTH = 4000.0  # Å
const MACLEOD2010_REF_MAGNITUDE = -23.0    # M_i
const MACLEOD2010_REF_BH_MASS = 1e9        # M☉

"""
    QuasarDRW

DRW model parameterized by physical quasar properties following MacLeod et al. (2010).

This struct allows generating realistic quasar variability based on physical parameters
rather than specifying τ and σ directly.

# Fields
- `M_BH::Float64`: Black hole mass in solar masses (M☉)
- `M_i::Float64`: Absolute i-band magnitude
- `lambda_RF::Float64`: Rest-frame wavelength in Angstroms (default: 4000 Å)
- `redshift::Float64`: Redshift (default: 0.0, used for time dilation)

# Example
```julia
# Create a quasar DRW model for a 10^8 M☉ black hole with M_i = -25
quasar = QuasarDRW(M_BH=1e8, M_i=-25.0)

# Get the predicted DRW parameters
tau = macleod2010_tau(quasar)      # Characteristic timescale in days
sf_inf = macleod2010_SF_inf(quasar)  # Asymptotic SF amplitude in mag

# Generate a lightcurve
times, lc = generate_quasar_drw_lightcurve(1000, 1.0, quasar)
```
"""
struct QuasarDRW
    M_BH::Float64      # Black hole mass in M☉
    M_i::Float64       # Absolute i-band magnitude
    lambda_RF::Float64 # Rest-frame wavelength in Å
    redshift::Float64  # Redshift
end

"""
    QuasarDRW(; M_BH, M_i, lambda_RF=4000.0, redshift=0.0)

Construct a QuasarDRW with keyword arguments.

# Arguments
- `M_BH`: Black hole mass in solar masses (required)
- `M_i`: Absolute i-band magnitude (required)
- `lambda_RF`: Rest-frame wavelength in Angstroms (default: 4000.0)
- `redshift`: Redshift (default: 0.0)
"""
function QuasarDRW(; M_BH::Float64, M_i::Float64, 
                    lambda_RF::Float64=4000.0, redshift::Float64=0.0)
    return QuasarDRW(M_BH, M_i, lambda_RF, redshift)
end

"""
    QuasarDRW(M_BH; M_i=nothing, lambda_RF=4000.0, redshift=0.0)

Construct QuasarDRW from black hole mass, optionally estimating M_i from M_BH.

If `M_i` is not provided, it is estimated using the M_BH-M_i relation from
MacLeod et al. (2010) Equation 11: log(M_BH/M☉) = 2.0 - 0.27*M_i

# Arguments
- `M_BH`: Black hole mass in solar masses
- `M_i`: Absolute i-band magnitude (optional, estimated from M_BH if not provided)
- `lambda_RF`: Rest-frame wavelength in Angstroms (default: 4000.0)
- `redshift`: Redshift (default: 0.0)
"""
function QuasarDRW(M_BH::Float64; M_i::Union{Float64, Nothing}=nothing, 
                   lambda_RF::Float64=4000.0, redshift::Float64=0.0)
    if M_i === nothing
        M_i = estimate_Mi_from_MBH(M_BH)
    end
    return QuasarDRW(M_BH, M_i, lambda_RF, redshift)
end

"""
    macleod2010_tau(M_BH, M_i, lambda_RF)
    macleod2010_tau(quasar::QuasarDRW)

Compute the DRW characteristic timescale τ using MacLeod et al. (2010) scaling relations.

Returns the rest-frame characteristic timescale in days.

# Formula (Equation 7, Table 1 row 10):
    log(τ/days) = 2.4 + 0.17*log(λ_RF/4000Å) + 0.03*(M_i+23) + 0.21*log(M_BH/10^9 M☉)

# Arguments
- `M_BH::Float64`: Black hole mass in solar masses
- `M_i::Float64`: Absolute i-band magnitude
- `lambda_RF::Float64`: Rest-frame wavelength in Angstroms

# Returns
- `tau::Float64`: Characteristic timescale in days (rest-frame)

# Example
```julia
# τ for a 10^9 M☉ black hole at reference values
tau = macleod2010_tau(1e9, -23.0, 4000.0)  # ≈ 251 days

# τ for a 10^8 M☉ black hole
tau = macleod2010_tau(1e8, -23.0, 4000.0)  # ≈ 154 days
```
"""
function macleod2010_tau(M_BH::Float64, M_i::Float64, lambda_RF::Float64)
    c = MACLEOD2010_TAU_COEFFS
    
    log_tau = c.A + 
              c.B * log10(lambda_RF / MACLEOD2010_REF_WAVELENGTH) +
              c.C * (M_i - MACLEOD2010_REF_MAGNITUDE) +
              c.D * log10(M_BH / MACLEOD2010_REF_BH_MASS)
    
    return 10.0^log_tau
end

function macleod2010_tau(quasar::QuasarDRW)
    return macleod2010_tau(quasar.M_BH, quasar.M_i, quasar.lambda_RF)
end

"""
    break_frequency_from_mass(log_mass; M_i=-23.0, lambda_RF=4000.0)

Compute the PSD break frequency from black hole mass using MacLeod et al. (2010) scaling.

The break frequency is derived from the characteristic timescale τ:
    ν_b = 1 / (2π × τ)

where τ is computed using the MacLeod et al. (2010) relation.

# Arguments
- `log_mass::Float64`: Log10 of black hole mass in solar masses
- `M_i::Float64`: Absolute i-band magnitude (default: -23.0, typical quasar)
- `lambda_RF::Float64`: Rest-frame wavelength in Angstroms (default: 4000.0)

# Returns
- `(nu_b, log_nu_b, tau)::Tuple{Float64,Float64,Float64}`: Break frequency [1/days], 
   log10(ν_b), and characteristic timescale τ [days]

# Example
```julia
nu_b, log_nu_b, tau = break_frequency_from_mass(8.0)  # 10^8 M_sun BH
# Returns ν_b ≈ 1e-3 /day, τ ≈ 154 days

nu_b, log_nu_b, tau = break_frequency_from_mass(9.0)  # 10^9 M_sun BH  
# Returns ν_b ≈ 6e-4 /day, τ ≈ 250 days
```
"""
function break_frequency_from_mass(log_mass::Float64; 
                                    M_i::Float64=-23.0, 
                                    lambda_RF::Float64=4000.0)
    M_BH = 10.0^log_mass
    tau = macleod2010_tau(M_BH, M_i, lambda_RF)
    nu_b = 1.0 / (2π * tau)
    log_nu_b = log10(nu_b)
    return (nu_b, log_nu_b, tau)
end

"""
    macleod2010_SF_inf(M_BH, M_i, lambda_RF)
    macleod2010_SF_inf(quasar::QuasarDRW)

Compute the asymptotic structure function SF∞ using MacLeod et al. (2010) scaling relations.

SF∞ is the long-timescale (Δt >> τ) structure function amplitude in magnitudes.
It is related to the DRW amplitude σ by: SF∞ = σ * √2

# Formula (Equation 7, Table 1 row 5):
    log(SF∞/mag) = -0.51 + (-0.479)*log(λ_RF/4000Å) + 0.131*(M_i+23) + 0.18*log(M_BH/10^9 M☉)

# Arguments
- `M_BH::Float64`: Black hole mass in solar masses
- `M_i::Float64`: Absolute i-band magnitude
- `lambda_RF::Float64`: Rest-frame wavelength in Angstroms

# Returns
- `SF_inf::Float64`: Asymptotic structure function amplitude in magnitudes

# Example
```julia
# SF∞ for a 10^9 M☉ black hole at reference values
sf = macleod2010_SF_inf(1e9, -23.0, 4000.0)  # ≈ 0.31 mag

# SF∞ for a brighter quasar (less variable)
sf = macleod2010_SF_inf(1e9, -26.0, 4000.0)  # ≈ 0.21 mag
```
"""
function macleod2010_SF_inf(M_BH::Float64, M_i::Float64, lambda_RF::Float64)
    c = MACLEOD2010_SF_COEFFS
    
    log_SF = c.A + 
             c.B * log10(lambda_RF / MACLEOD2010_REF_WAVELENGTH) +
             c.C * (M_i - MACLEOD2010_REF_MAGNITUDE) +
             c.D * log10(M_BH / MACLEOD2010_REF_BH_MASS)
    
    return 10.0^log_SF
end

function macleod2010_SF_inf(quasar::QuasarDRW)
    return macleod2010_SF_inf(quasar.M_BH, quasar.M_i, quasar.lambda_RF)
end

"""
    macleod2010_sigma(M_BH, M_i, lambda_RF)
    macleod2010_sigma(quasar::QuasarDRW)

Compute the DRW amplitude σ (RMS variability) from MacLeod et al. (2010) relations.

The relationship between SF∞ and σ is: SF∞ = σ * √2
Therefore: σ = SF∞ / √2

# Returns
- `sigma::Float64`: DRW amplitude (RMS variability) in magnitudes
"""
function macleod2010_sigma(M_BH::Float64, M_i::Float64, lambda_RF::Float64)
    sf_inf = macleod2010_SF_inf(M_BH, M_i, lambda_RF)
    return sf_inf / sqrt(2.0)
end

function macleod2010_sigma(quasar::QuasarDRW)
    return macleod2010_sigma(quasar.M_BH, quasar.M_i, quasar.lambda_RF)
end

"""
    estimate_MBH_from_Mi(M_i; add_scatter=false, rng=Random.GLOBAL_RNG)

Estimate black hole mass from absolute i-band magnitude using MacLeod et al. (2010) relation.

# Formula (Equation 11):
    log(M_BH/M☉) = μ = 2.0 - 0.27 * M_i

With intrinsic scatter:
    σ = 0.58 + 0.011 * M_i

# Arguments
- `M_i::Float64`: Absolute i-band magnitude
- `add_scatter::Bool`: If true, add Gaussian scatter to the estimate (default: false)
- `rng::AbstractRNG`: Random number generator for scatter

# Returns
- `M_BH::Float64`: Estimated black hole mass in solar masses

# Example
```julia
# Estimate M_BH for a quasar with M_i = -25
M_BH = estimate_MBH_from_Mi(-25.0)  # ≈ 3.2 × 10^8 M☉

# With scatter
M_BH = estimate_MBH_from_Mi(-25.0, add_scatter=true)
```
"""
function estimate_MBH_from_Mi(M_i::Float64; add_scatter::Bool=false, 
                               rng::AbstractRNG=Random.GLOBAL_RNG)
    # MacLeod+2010 Equation 11
    log_MBH_mean = 2.0 - 0.27 * M_i
    
    if add_scatter
        sigma = 0.58 + 0.011 * M_i
        log_MBH = log_MBH_mean + sigma * randn(rng)
    else
        log_MBH = log_MBH_mean
    end
    
    return 10.0^log_MBH
end

"""
    estimate_Mi_from_MBH(M_BH)

Estimate absolute i-band magnitude from black hole mass (inverse of Equation 11).

# Formula:
    M_i = (2.0 - log(M_BH/M☉)) / 0.27

# Arguments
- `M_BH::Float64`: Black hole mass in solar masses

# Returns
- `M_i::Float64`: Estimated absolute i-band magnitude
"""
function estimate_Mi_from_MBH(M_BH::Float64)
    return (2.0 - log10(M_BH)) / 0.27
end

"""
    get_drw_carma(quasar::QuasarDRW)

Convert QuasarDRW to DRW_CARMA using MacLeod+2010 scaling relations.

Returns a DRW_CARMA struct with amplitude and timescale computed from physical parameters.
"""
function get_drw_carma(quasar::QuasarDRW)
    tau = macleod2010_tau(quasar)
    sigma = macleod2010_sigma(quasar)
    return DRW_CARMA(sigma, tau)
end

#==============================================================================#
#           Lightcurve Generation with Physical Parameters
#==============================================================================#

"""
    generate_quasar_drw_lightcurve(N, dt, quasar::QuasarDRW; 
                                    mean_mag=0.0, method=:fourier,
                                    extra_time_factor=8, rng=Random.GLOBAL_RNG)

Generate a DRW lightcurve for a quasar with physically-motivated parameters.

Uses MacLeod et al. (2010) scaling relations to compute τ and σ from black hole mass,
luminosity, and wavelength.

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days (observer frame)
- `quasar::QuasarDRW`: Quasar physical parameters

# Keyword Arguments
- `mean_mag::Float64=0.0`: Mean magnitude of output lightcurve
- `method::Symbol=:fourier`: Generation method (:fourier or :gp)
- `extra_time_factor::Int=8`: For Fourier method, factor to extend time series
- `rng::AbstractRNG`: Random number generator

# Returns
- `times::Vector{Float64}`: Time array in days (observer frame)
- `lightcurve::Vector{Float64}`: Lightcurve values in magnitudes

# Notes
- Time dilation is applied: dt_rest = dt_obs / (1+z)
- The lightcurve is generated in the rest frame and returned in observer frame times

# Example
```julia
# Generate lightcurve for a 10^8 M☉ black hole at z=1
quasar = QuasarDRW(M_BH=1e8, M_i=-25.0, redshift=1.0)
times, lc = generate_quasar_drw_lightcurve(1000, 1.0, quasar)

# Print the derived parameters
println("τ (rest frame): ", macleod2010_tau(quasar), " days")
println("SF∞: ", macleod2010_SF_inf(quasar), " mag")
```
"""
function generate_quasar_drw_lightcurve(N::Int, dt::Float64, quasar::QuasarDRW;
                                         mean_mag::Float64=0.0,
                                         method::Symbol=:fourier,
                                         extra_time_factor::Int=8,
                                         rng::AbstractRNG=Random.GLOBAL_RNG)
    # Get DRW parameters from physical properties
    tau_rest = macleod2010_tau(quasar)
    sigma = macleod2010_sigma(quasar)
    
    # Apply time dilation for observed frame
    z = quasar.redshift
    tau_obs = tau_rest * (1.0 + z)
    
    if method == :fourier
        # Use Fourier method with broken power-law PSD
        psd = DRWPSD(tau_obs)
        times, lightcurve = generate_lightcurve_from_psd(
            psd, N, dt;
            mean_mag=mean_mag,
            std_mag=sigma,
            extra_time_factor=extra_time_factor,
            rng=rng
        )
    elseif method == :gp
        # Use GP method
        drw = DRW_CARMA(sigma, tau_obs)
        times, lightcurve = generate_drw_lightcurve_gp(N, dt, drw; 
                                                        mean_val=mean_mag, 
                                                        rng=rng)
    else
        error("Unknown method: $method. Use :fourier or :gp")
    end
    
    return times, lightcurve
end

"""
    generate_quasar_drw_lightcurve(N, dt, M_BH; M_i=nothing, lambda_RF=4000.0, 
                                    redshift=0.0, kwargs...)

Convenience function to generate quasar DRW lightcurve from black hole mass.

# Arguments
- `N::Int`: Number of time points
- `dt::Float64`: Time step in days
- `M_BH::Float64`: Black hole mass in solar masses

# Keyword Arguments
- `M_i`: Absolute i-band magnitude (optional, estimated from M_BH if not provided)
- `lambda_RF`: Rest-frame wavelength in Angstroms (default: 4000.0)
- `redshift`: Redshift (default: 0.0)
- Additional kwargs passed to generate_quasar_drw_lightcurve

# Example
```julia
# Generate lightcurve for 10^8 M☉ black hole
times, lc = generate_quasar_drw_lightcurve(1000, 1.0, 1e8)

# With specific luminosity
times, lc = generate_quasar_drw_lightcurve(1000, 1.0, 1e8; M_i=-26.0, redshift=0.5)
```
"""
function generate_quasar_drw_lightcurve(N::Int, dt::Float64, M_BH::Float64;
                                         M_i::Union{Float64, Nothing}=nothing,
                                         lambda_RF::Float64=4000.0,
                                         redshift::Float64=0.0,
                                         kwargs...)
    quasar = QuasarDRW(M_BH; M_i=M_i, lambda_RF=lambda_RF, redshift=redshift)
    return generate_quasar_drw_lightcurve(N, dt, quasar; kwargs...)
end

"""
    typical_quasar_params(M_BH)

Return typical DRW parameters for a quasar with given black hole mass.

Estimates M_i from M_BH and returns τ and SF∞ at the reference wavelength (4000 Å).

# Returns
Named tuple with fields:
- `tau`: Characteristic timescale in days
- `SF_inf`: Asymptotic structure function in mag
- `sigma`: DRW amplitude (RMS) in mag
- `M_i`: Estimated absolute i-band magnitude

# Example
```julia
params = typical_quasar_params(1e8)
println("For 10^8 M☉: τ = ", params.tau, " days, SF∞ = ", params.SF_inf, " mag")
```
"""
function typical_quasar_params(M_BH::Float64)
    M_i = estimate_Mi_from_MBH(M_BH)
    lambda_RF = 4000.0
    
    tau = macleod2010_tau(M_BH, M_i, lambda_RF)
    SF_inf = macleod2010_SF_inf(M_BH, M_i, lambda_RF)
    sigma = SF_inf / sqrt(2.0)
    
    return (tau=tau, SF_inf=SF_inf, sigma=sigma, M_i=M_i)
end

"""
    print_drw_parameters(quasar::QuasarDRW)

Print the DRW parameters derived from quasar physical properties.
"""
function print_drw_parameters(quasar::QuasarDRW)
    tau = macleod2010_tau(quasar)
    sf_inf = macleod2010_SF_inf(quasar)
    sigma = macleod2010_sigma(quasar)
    
    println("QuasarDRW Parameters (MacLeod et al. 2010)")
    println("==========================================")
    println("Physical properties:")
    println("  M_BH     = ", @sprintf("%.2e", quasar.M_BH), " M☉")
    println("  M_i      = ", @sprintf("%.2f", quasar.M_i), " mag")
    println("  λ_RF     = ", @sprintf("%.0f", quasar.lambda_RF), " Å")
    println("  z        = ", @sprintf("%.3f", quasar.redshift))
    println()
    println("Derived DRW parameters:")
    println("  τ (rest) = ", @sprintf("%.1f", tau), " days")
    println("  τ (obs)  = ", @sprintf("%.1f", tau * (1 + quasar.redshift)), " days")
    println("  SF∞      = ", @sprintf("%.3f", sf_inf), " mag")
    println("  σ        = ", @sprintf("%.3f", sigma), " mag (RMS)")
end
