#!/usr/bin/env julia
#
# Load the released broad-line-region (BLR) model and invert a velocity-resolved
# reverberation campaign into a 2D transfer map Ψ(τ, v).
#
# Run from the repository root:
#   julia --project=. examples/predict_blr_sample.jl

using Flux, HDF5, JLD2, Printf, Statistics
cd(joinpath(@__DIR__, ".."))        # data paths below are relative to the repository root

include(joinpath(@__DIR__, "../src/blr/blr_common.jl"))
include(joinpath(@__DIR__, "../src/blr/blr_campaigns.jl"))
include(joinpath(@__DIR__, "../src/blr/load_blr_data.jl"))
include(joinpath(@__DIR__, "../src/blr/blr_model.jl"))
using .BLRCommon, .BLRData, .BLRModel

# ── 1. Load the model ────────────────────────────────────────────────────────
model, model_config = load_blr_model(
    "models/blr/models_nested1d_signed_hybrid25_v1/member_004/model_final.jld2")
Flux.testmode!(model)

τ = lag_grid()        # 259 lags: -8, -7, …, 250 days
v = velocity_grid()   # 51 velocity bins: -10,000 … 10,000 km/s

# ── 2. Load test-split campaigns from the shipped tensor cache ───────────────
cache = "data/blr/samples/blr_test_sample_tensor_cache.h5"
idx = split_indices(cache, :test)[1:4]
X, Y, Ydrv = load_batch(cache, idx)
# X: (3653 days × 158 channels × n) — 51 line-flux + 51 line-σ velocity channels,
#    spectral mask, continuum flux/σ/mask, campaign window, 51-bin mean line profile
# Y: (259 lags × 51 velocities × n) true Ψ(τ, v), scaled to sum to 50
# Ydrv: (3653 days × 2 × n) true driving lightcurve (ch 1; mean-subtracted inside the
#       campaign window, zero outside) and the campaign-window mask (ch 2)

# ── 3. Predict ───────────────────────────────────────────────────────────────
tf_out, drv_out = model(X)              # both heads; predict_blr_tf(model, X) gives the map alone
Ψ̂ = max.(tf_out, 0f0)                   # (259 × 51 × n) transfer map
drv = drv_out[:, 1, :]                  # (3653 × n) predicted driving lightcurve

lag_centroid(ψ) = sum(τ .* vec(sum(ψ; dims=2))) / sum(ψ)
vel_centroid(ψ) = sum(v .* vec(sum(ψ; dims=1))) / sum(ψ)
println("\nLag / velocity centroids, predicted (true), and driving-lightcurve correlation:")
for i in eachindex(idx)
    ψ̂, ψ = Ψ̂[:, :, i], max.(Y[:, :, i], 0f0)
    win = Ydrv[:, 2, i] .== 1             # compare drivers only inside the campaign window
    @printf("campaign %d: τ̄ = %6.1f (%6.1f) d   v̄ = %7.0f (%7.0f) km/s   image corr = %.2f   driving corr = %.2f\n",
            i, lag_centroid(ψ̂), lag_centroid(ψ), vel_centroid(ψ̂), vel_centroid(ψ), cor(vec(ψ̂), vec(ψ)),
            cor(drv[win, i], Ydrv[win, 1, i]))
end

# ── 4. Your own campaign ─────────────────────────────────────────────────────
# `observation_to_tensors` builds the 158-channel input from raw epochs. Spectra must
# already be binned onto `velocity_grid()` (51 bins, -10,000 … 10,000 km/s, continuum
# subtracted); times are in days from the campaign start. ψ/driver fields are only
# used for training targets, so placeholders are fine for inference.
own_input(spec_epochs, spec_flux, spec_sigma, cont_epochs, cont_flux, cont_sigma, baseline_days) =
    observation_to_tensors((; spec_epochs, spec_flux, spec_sigma, cont_epochs, cont_flux,
        cont_sigma, baseline_days, psi_target=ones(Float32, length(v), 2),
        tau_native=[0.0, 1.0], driver_grid=zeros(Float32, length(time_grid())))).X

# Demonstrate on the first shipped campaign's raw epochs; this reproduces X exactly.
x = jldopen("data/blr/samples/blr_test_sample_crossed.jld2") do f
    o = f["observations/$(idx[1])"]
    own_input(o["spec_epochs"], o["spec_flux"], o["spec_sigma"],
              o["cont_epochs"], o["cont_flux"], o["cont_sigma"], o["baseline_days"])
end
@assert x ≈ X[:, :, 1]
ψ̂_own = max.(predict_blr_tf(model, reshape(x, size(x)..., 1)), 0f0)[:, :, 1]
@printf("\nOwn-campaign path: τ̄ = %.1f d, v̄ = %.0f km/s\n", lag_centroid(ψ̂_own), vel_centroid(ψ̂_own))
