#!/usr/bin/env julia
#
# Load one released accretion-disk (AD) model and invert lightcurves into six-band
# transfer functions Ψ(τ) and a driving lightcurve.
#
# Run from the repository root:
#   julia --project=. examples/predict_ad_sample.jl
#
# Part 1 runs on a shipped validation sample, where the true Ψ is known.
# Part 2 shows how to build the model input from your own (t, mag) lightcurves.

using Flux, JLD2, Printf, Statistics
cd(joinpath(@__DIR__, ".."))        # paths below are relative to the repository root

include(joinpath(@__DIR__, "../src/DCNN.jl"))               # architecture + load_dual_head
include(joinpath(@__DIR__, "../src/ad/load_rubin_data.jl")) # loadRubinData, build_obs_mask

# ── 1. Load a model ──────────────────────────────────────────────────────────
run_dir = "models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_10yr_" *
          "trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange"
cfg = load(joinpath(run_dir, "training_config.jld2"))   # architecture + data settings

model = load_dual_head((cfg["nT"], cfg["nInputChannels"], 1);
    maxChannels     = cfg["maxChannels"],
    dropout_rate    = cfg["dropout_rate"],
    nOutputChannels = cfg["nOutputChannels"],
    nT_out          = cfg["nT_out"],
    arch            = cfg["arch"],
    fname           = joinpath(run_dir, "member_030", "model_final.jld2"))
Flux.testmode!(model)   # disable dropout

# Output lag grid: τ = -30, -29.5, …, 199.5 days for every released AD model.
τ = collect(range(-cfg["nT_neg"] * cfg["dt_out"]; step=cfg["dt_out"], length=cfg["nT_out"]))

# ── 2. Load a validation sample ──────────────────────────────────────────────
# trainFrac=1.0 + shuffle=false returns every sample, in sorted-ID order, as "train".
(X, Y, Ydrv), _ = loadRubinData("data/ad/samples/ddf_10yr_va_validation_sample.jld2";
    nT         = cfg["nT"],
    t_max_days = cfg["t_max_days"],
    trainFrac  = 1.0, shuffle = false,
    use_drw    = false,                       # released models use linear gap filling
    use_color  = cfg["nInputChannels"] == 18, # released models: 12 channels, no colour
    nT_out     = cfg["nT_out"], nT_neg = cfg["nT_neg"], dt_out = cfg["dt_out"],
    y_scale    = cfg["y_scale"], target_tf = Symbol(cfg["target_tf"]))
# X: (3653 days × 12 channels × n) = 6 mean-subtracted lightcurves [mag] + 6 obs masks
# Y: (460 lags × 6 bands × n) true Ψ, scaled so the u band sums to y_scale

# ── 3. Predict ───────────────────────────────────────────────────────────────
n = 4
tf_out, drv_out = model(X[:, :, 1:n])
Ψ̂ = max.(primary_tf_output(tf_out), 0f0)   # (460 × 6 × n); negative values are noise
drv = drv_out[:, 1, :]                      # (3653 × n) predicted driving lightcurve [mag]

mean_delay(ψ) = sum(τ .* ψ) / sum(ψ)
w1(ψ̂, ψ) = cfg["dt_out"] * sum(abs.(cumsum(ψ̂ ./ sum(ψ̂)) .- cumsum(ψ ./ sum(ψ))))

println("\nMean delay [days], predicted (true), and W1 distance [days]:")
for i in 1:n
    @printf("sample %d:", i)
    for (b, band) in enumerate("ugrizy")
        ψ̂, ψ = Ψ̂[:, b, i], max.(Y[:, b, i], 0f0)
        @printf("  %c %5.1f (%5.1f) W1=%.2f", band, mean_delay(ψ̂), mean_delay(ψ), w1(ψ̂, ψ))
    end
    @printf("  | driving corr=%.2f\n", cor(drv[:, i], Ydrv[:, 1, i]))
end

# ── 4. Your own lightcurves ──────────────────────────────────────────────────
# `obs` holds one (t, mag) pair per LSST band in ugrizy order. `t` is in days from the
# start of the campaign (0 ≤ t ≤ cfg["t_max_days"]: 365.25 for the 1yr model, 1095.75 for
# 3yr, 3652.5 otherwise). A band with no data is (Float64[], Float64[]).
# Each band is mean-subtracted and linearly interpolated onto the 1-day grid, exactly as
# in training. For the continuous-baseline (cont) models, pass `span_days` = the
# campaign length so that the input is zeroed beyond it.
function lightcurves_to_input(obs; nT=3653, t_max_days=3652.5, span_days=nothing)
    t_grid = collect(range(0.0, t_max_days; length=nT))
    X = zeros(Float32, nT, 12, 1)
    for (b, (t, mag)) in enumerate(obs)
        isempty(t) && continue
        X[:, 6 + b, 1] = build_obs_mask(Float64.(t), t_grid; radius=0.5)
        ord = sortperm(t)
        ts, ms = Float64.(t[ord]), Float64.(mag[ord]) .- mean(mag)
        keep = [true; diff(ts) .> 1e-6]
        ts, ms = ts[keep], ms[keep]
        X[:, b, 1] = length(ts) < 2 ? fill(Float32(ms[1]), nT) :
            Float32.(LinearInterpolation(ts, ms; extrapolation_bc=Interpolations.Flat()).(t_grid))
    end
    if !isnothing(span_days)
        X[t_grid .> span_days, :, 1] .= 0f0
    end
    return X
end

# Demonstrate on the first shipped sample's raw observations. This reproduces X exactly.
obs = jldopen("data/ad/samples/ddf_10yr_va_validation_sample.jld2") do f
    id = sort(collect(keys(f["samples"])); by=s -> parse(Int, s))[1]
    [(f["samples/$id/rubin_$(b)_t"], f["samples/$id/rubin_$(b)_mag"]) for b in "ugrizy"]
end
x = lightcurves_to_input(obs; nT=cfg["nT"], t_max_days=cfg["t_max_days"])
@assert x ≈ X[:, :, 1:1]
Ψ̂_own = max.(primary_tf_output(model(x)[1]), 0f0)[:, :, 1]
@printf("\nOwn-lightcurve path: u-band mean delay %.1f d, y-band %.1f d\n",
        mean_delay(Ψ̂_own[:, 1]), mean_delay(Ψ̂_own[:, 6]))
