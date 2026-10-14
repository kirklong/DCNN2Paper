#!/usr/bin/env julia
"""
    train_rubin.jl

Training entry point for the 6-band Rubin/LSST CNN.

Network: tuned progressive multi-scale dual-head U-Net with 12 or 18 input
         channels and 6 output channels (one transfer function Ψ(τ) per band).

Usage:
    julia training/ad/train_rubin.jl <rubin.jld2> [save_dir] [flags...]

Flags:
  --drw_cache P       HDF5 cache from preprocess_drw.py
  --epochs N          Max training epochs per member          (default: 100)
  --n_ensemble N      Number of ensemble members              (default: 20)
  --batch_size N      Mini-batch size                         (default: 64)
  --n_augment N       DRW augmentation draws per sample       (default: 3)
  --lr F              Learning rate                           (default: 3e-4)
  --max_channels N    Max CNN feature channels                (default: 32)
  --train_frac F      Train/val split fraction                (default: 0.8)
  --lambda_tv F       TV regularisation initial weight        (default: 0.05)
  --lambda_curv F     Curvature regularisation initial weight (default: 0.005)
  --decay F           Regularisation decay factor per epoch   (default: 0.95)
  --autostop_memory N Epochs without validation improvement before
                      the first LR reduction                  (default: 15)
  --autostop_extend N Extra epochs granted after each LR halving (default: 10)
  --autostop_rounds N LR halvings allowed before stopping     (default: 2)
  --autostop_min_delta F  Relative improvement in validation W1 that counts as
                      progress; larger = stops sooner            (default: 0.01)
  --seed N            RNG seed for data split                 (default: 42)
  --nT N              Time-grid length                        (default: 3653)
  --t_max_days F      Input lightcurve span in days           (default: 3652.5)
  --nT_out N          Output time points (model output length) (default: 300)
  --nT_neg N          Negative-lag time points in output      (default: 20)
  --dt_out F          Output bin width in days                (default: 1.0)
  --support_weight F  Loss weight for non-zero TF region      (default: 10.0)
  --zero_weight F     Loss weight for zero TF region          (default: 0.1)
  --arch NAME         Architecture (default: unet_attn_prog_tuned_ms)
  --mse_weight F      Plain MSE weight in TF loss             (default: 1.0)
  --moment_mean F     Mean-delay moment loss weight           (default: 0.3)
  --moment_width F    Width moment loss weight                (default: 0.1)
  --moment_skew F     Skewness moment loss weight             (default: 0.05)
  --resume_from PATH  Load models from PATH and continue training
  --member_start N    Skip to member N (1-indexed)            (default: 1)
  --dropout_rate F    CNN dropout rate                        (default: 0.1)
  --weight_decay F    AdamW decoupled weight decay (0 = plain Adam) (default: 0.0)
  --aug_noise_frac F  Per-epoch Gaussian noise on lightcurve channels,
                      as a fraction of each band's own std          (default: 0.0)
  --aug_band_dropout F  Per-epoch probability of blanking a whole band (default: 0.0)
  --alpha_drv_init F  Initial driving-head loss weight        (default: 1.0)
  --alpha_drv_min F   Minimum driving-head loss weight        (default: 0.1)
  --alpha_drv_decay F Per-epoch decay of driving weight       (default: 0.95)
  --target_tf NAME    Target TF: pure | observed              (default: pure)
  --skip_eval         Skip ensemble evaluation after training
  --eval_only         Load models, run eval only — no training
  --stage1_epochs N   Epochs for stage-1 mixed training          (default: 0)
  --stage2_epochs N   Epochs for stage-2 filtered finetune       (default: 0)
  --stage1_train_frac F Fraction of train split used in stage 1  (default: 1.0)
  --stage2_obs_density_mode NAME  Train stage 2 on obs-density mode (default: none)
  --val_obs_density_mode NAME     Validation subset obs-density mode (default: none)
  --eval_obs_density_mode NAME    Ensemble-eval subset obs-density mode (default: val mode)
  --disable_autostop Disable autostop so all requested epochs run
  --autostop_metric NAME  Metric gating autostop + checkpointing: w1 | loss (default: w1)
  --band_weight MODE  Per-band loss reweighting: none | mean | per_sample (default: per_sample)
  --band_weight_clamp F  Clamp fraction for per_sample band weights (caps w at (1/F)^2) (default: 0.3)
  --w1_weight F       Differentiable W1 loss weight (primary output only) (default: 0.2)
  --logtail_weight F  Log-domain tail-sensitivity loss weight            (default: 0.1)
  --logtail_eps F     Floor for the log-tail term's relative-error scale (default: 0.01)
  --neg_penalty_weight F  Negative-lag leakage penalty weight            (default: 1.0)

Example:
    julia training/ad/train_rubin.jl challenge/rubin_training_10k.jld2 rubin_models_10k/ \\
        --drw_cache challenge/drw_cache_10k.h5 --epochs 20 --n_ensemble 5
"""

if "--no_dual_head" in ARGS
    error("Retired option --no_dual_head is unsupported; train_rubin.jl requires dual-head training.")
end

using Flux
using JLD2
using Statistics
using Random
using CUDA       # optional GPU; remove if unavailable

# ── Local includes ─────────────────────────────────────────────────────────────
include(joinpath(@__DIR__, "../../src/DCNN.jl"))
include(joinpath(@__DIR__, "../../src/ad/load_rubin_data.jl"))

function normalize_optional_mode(value::AbstractString)
    value_l = lowercase(strip(value))
    return value_l in ("", "all", "any") ? "" : value_l
end

function discover_sample_ids(fname::String)
    sample_ids = Int[]
    jldopen(fname, "r") do f
        haskey(f, "samples") || error("No `samples` group found in $fname")
        for sk in keys(f["samples"])
            push!(sample_ids, parse(Int, sk))
        end
    end
    sort!(sample_ids)
    return sample_ids
end

function read_sample_obs_density_modes(fname::String, sample_ids::Vector{Int})
    modes = Vector{String}(undef, length(sample_ids))
    jldopen(fname, "r") do f
        for (i, sample_id) in enumerate(sample_ids)
            prefix = "samples/$sample_id"
            modes[i] = if haskey(f[prefix], "rubin_obs_density_mode")
                normalize_optional_mode(String(f["$prefix/rubin_obs_density_mode"]))
            else
                "native"
            end
        end
    end
    return modes
end

function compute_split_sample_orders(n_samples::Int; trainFrac::Float64, shuffle::Bool, seed::Int)
    rng = MersenneTwister(seed + 99)
    sample_perm = shuffle ? Random.shuffle(rng, 1:n_samples) : collect(1:n_samples)
    n_train_samples = floor(Int, n_samples * trainFrac)
    train_positions = sample_perm[1:n_train_samples]
    test_positions = sample_perm[n_train_samples+1:end]
    return train_positions, test_positions
end

function expand_sample_keep(sample_keep::AbstractVector{Bool}, n_augment::Int)
    idx = Int[]
    sizehint!(idx, count(identity, sample_keep) * n_augment)
    for (sample_pos, keep) in enumerate(sample_keep)
        keep || continue
        base = (sample_pos - 1) * n_augment
        for k in 1:n_augment
            push!(idx, base + k)
        end
    end
    return idx
end

function subset_triplet(X, Y, Ydrv, idx::Vector{Int})
    return view(X, :, :, idx), view(Y, :, :, idx), view(Ydrv, :, :, idx)
end

function subset_pair(X, Y, idx::Vector{Int})
    return view(X, :, :, idx), view(Y, :, :, idx)
end

function summarize_mode_counts(modes::Vector{String})
    counts = Dict{String, Int}()
    for mode in modes
        counts[mode] = get(counts, mode, 0) + 1
    end
    return counts
end

function describe_mode_counts(label::String, modes::Vector{String})
    counts = summarize_mode_counts(modes)
    ordered = sort(collect(keys(counts)))
    summary = isempty(ordered) ? "(none)" : join(["$mode=$(counts[mode])" for mode in ordered], ", ")
    println("  $label: $summary")
end

function save_loss_bundle(path::String, losses, w1_metrics; epochs, extras...)
    jldsave(path;
        losses=losses,
        train_losses=vec(losses[1, :]),
        val_losses=vec(losses[2, :]),
        w1_metrics=w1_metrics,
        train_w1=isnothing(w1_metrics) ? Float64[] : vec(w1_metrics[1, :]),
        val_w1=isnothing(w1_metrics) ? Float64[] : vec(w1_metrics[2, :]),
        epochs=epochs,
        extras...)
end

function concat_stage_metric(stage1, stage2)
    if isnothing(stage1) || isnothing(stage2)
        return nothing
    end
    size(stage2, 2) <= 1 && return stage1
    return hcat(stage1, stage2[:, 2:end])
end

# ── Fixed architecture constants ───────────────────────────────────────────────
# nInputChannels set after flag parsing (18 with color, 12 without)
const nOutputChannels = 6    # one TF per LSST band (ugrizy)

# ── Defaults ───────────────────────────────────────────────────────────────────

if length(ARGS) < 1
    println("Usage: julia training/ad/train_rubin.jl <rubin.jld2> [save_dir] [flags...]\nRun with --help for flag listing.")
    exit(1)
end

rubin_path     = ARGS[1]
save_dir       = length(ARGS) >= 2 && !startswith(ARGS[2], "--") ? ARGS[2] : joinpath(@__DIR__, "../../models/ad/default_run/")
drw_cache      = nothing
maxEpochs      = 100
nEnsemble      = 20
nBatch         = 64
n_augment      = 3
learningRate   = 3e-4
maxChannels    = 32
trainFrac      = 0.8
λ_tv_init      = 0.05
λ_curv_init    = 0.005
decay          = 0.95
autostopMemory = 15
autostopExtend = 10
autostopRounds = 2
autostop_min_delta = 1e-2
seed           = 42
nT             = 3653
t_max_days     = 3652.5
nT_out         = 300
nT_neg         = 20
support_weight = 10.0f0
zero_weight    = 0.1f0
arch           = UNET_ATTN_PROG_TUNED_MS_ARCH
mse_weight     = 1.0
moment_mean_weight  = 0.3
moment_width_weight = 0.1
moment_skew_weight  = 0.05
resume_from    = nothing
member_start   = 1
dropout_rate   = 0.1
weight_decay     = 0.0
aug_noise_frac   = 0.0
aug_band_dropout = 0.0
alpha_drv_init  = 1.0
alpha_drv_min   = 0.1
alpha_drv_decay = 0.95
dt_out          = 1.0
no_color        = false
no_drw          = false
y_scale         = 50.0
target_tf       = :pure
skip_eval       = false
eval_only       = false
stage1_epochs   = 0
stage2_epochs   = 0
stage1_train_frac = 1.0
stage2_obs_density_mode = ""
val_obs_density_mode = ""
eval_obs_density_mode = ""
disable_autostop = false
autostop_metric  = "w1"
# per_sample rebalances the amplitude²-weighted MSE that ratio-preserved targets
# introduce; on the 50k DDF 10yr set it cut val W1 2.171 → 1.572 d and per-band
# ⟨τ⟩ MAE by 22–28% vs none. Fixed `mean` weights did not help (plateaued ~2.0–2.2).
band_weight_mode  = "per_sample"
band_weight_clamp = 0.3
# vc/vc_ctrl A/B on the 50k DDF 10yr va set (2026-07-19): these weights cut val W1
# 1.527 → 1.398 and AD-subset W1 1.831 → 1.597 vs an identical no-terms control,
# fixed AD y-band tail allocation ([40,80) pred 0.141→0.098 vs true 0.099; far tail
# 3.4× recovery) and cut neg-lag leakage 11× — with no gaussian/exponential
# regression. Defaults are therefore ON; use 0 to reproduce pre-vc behavior.
w1_weight          = 0.2
logtail_weight     = 0.1
logtail_eps        = 1e-2
neg_penalty_weight = 1.0

# ── Flag overrides ─────────────────────────────────────────────────────────────

if "--drw_cache"       in ARGS; drw_cache      =        ARGS[findfirst(==(  "--drw_cache"),      ARGS)+1]; end
if "--epochs"          in ARGS; maxEpochs      = parse(Int,     ARGS[findfirst(==(  "--epochs"),         ARGS)+1]); end
if "--n_ensemble"      in ARGS; nEnsemble      = parse(Int,     ARGS[findfirst(==(  "--n_ensemble"),     ARGS)+1]); end
if "--batch_size"      in ARGS; nBatch         = parse(Int,     ARGS[findfirst(==(  "--batch_size"),     ARGS)+1]); end
if "--n_augment"       in ARGS; n_augment      = parse(Int,     ARGS[findfirst(==(  "--n_augment"),      ARGS)+1]); end
if "--lr"              in ARGS; learningRate   = parse(Float64, ARGS[findfirst(==(  "--lr"),             ARGS)+1]); end
if "--max_channels"    in ARGS; maxChannels    = parse(Int,     ARGS[findfirst(==(  "--max_channels"),   ARGS)+1]); end
if "--train_frac"      in ARGS; trainFrac      = parse(Float64, ARGS[findfirst(==(  "--train_frac"),     ARGS)+1]); end
if "--lambda_tv"       in ARGS; λ_tv_init      = parse(Float64, ARGS[findfirst(==(  "--lambda_tv"),      ARGS)+1]); end
if "--lambda_curv"     in ARGS; λ_curv_init    = parse(Float64, ARGS[findfirst(==(  "--lambda_curv"),    ARGS)+1]); end
if "--decay"           in ARGS; decay          = parse(Float64, ARGS[findfirst(==(  "--decay"),          ARGS)+1]); end
if "--autostop_memory" in ARGS; autostopMemory = parse(Int,     ARGS[findfirst(==(  "--autostop_memory"),ARGS)+1]); end
if "--autostop_extend" in ARGS; autostopExtend = parse(Int,     ARGS[findfirst(==(  "--autostop_extend"),ARGS)+1]); end
if "--autostop_rounds" in ARGS; autostopRounds = parse(Int,     ARGS[findfirst(==(  "--autostop_rounds"),ARGS)+1]); end
if "--autostop_min_delta" in ARGS; autostop_min_delta = parse(Float64, ARGS[findfirst(==("--autostop_min_delta"),ARGS)+1]); end
if "--seed"            in ARGS; seed           = parse(Int,     ARGS[findfirst(==(  "--seed"),           ARGS)+1]); end
if "--nT"              in ARGS; nT             = parse(Int,     ARGS[findfirst(==(  "--nT"),             ARGS)+1]); end
if "--t_max_days"      in ARGS; t_max_days     = parse(Float64, ARGS[findfirst(==(  "--t_max_days"),     ARGS)+1]); end
if "--nT_out"          in ARGS; nT_out         = parse(Int,     ARGS[findfirst(==(  "--nT_out"),          ARGS)+1]); end
if "--nT_neg"          in ARGS; nT_neg         = parse(Int,     ARGS[findfirst(==(  "--nT_neg"),          ARGS)+1]); end
if "--dt_out"          in ARGS; dt_out         = parse(Float64, ARGS[findfirst(==(  "--dt_out"),          ARGS)+1]); end
if "--support_weight"  in ARGS; support_weight = Float32(parse(Float64, ARGS[findfirst(==("--support_weight"), ARGS)+1])); end
if "--zero_weight"     in ARGS; zero_weight    = Float32(parse(Float64, ARGS[findfirst(==("--zero_weight"),   ARGS)+1])); end
if "--arch"            in ARGS; arch           = normalize_arch(ARGS[findfirst(==("--arch"), ARGS)+1]); end
if "--mse_weight"      in ARGS; mse_weight     = parse(Float64, ARGS[findfirst(==("--mse_weight"),    ARGS)+1]); end
if "--moment_mean"     in ARGS; moment_mean_weight  = parse(Float64, ARGS[findfirst(==("--moment_mean"),  ARGS)+1]); end
if "--moment_width"    in ARGS; moment_width_weight = parse(Float64, ARGS[findfirst(==("--moment_width"), ARGS)+1]); end
if "--moment_skew"     in ARGS; moment_skew_weight  = parse(Float64, ARGS[findfirst(==("--moment_skew"),  ARGS)+1]); end
if "--resume_from"     in ARGS; resume_from    =        ARGS[findfirst(==("--resume_from"),  ARGS)+1]; end
if "--member_start"    in ARGS; member_start   = parse(Int,     ARGS[findfirst(==("--member_start"), ARGS)+1]); end
if "--dropout_rate"    in ARGS; dropout_rate    = parse(Float64, ARGS[findfirst(==("--dropout_rate"),    ARGS)+1]); end
if "--weight_decay"    in ARGS; weight_decay    = parse(Float64, ARGS[findfirst(==("--weight_decay"),    ARGS)+1]); end
if "--aug_noise_frac"  in ARGS; aug_noise_frac  = parse(Float64, ARGS[findfirst(==("--aug_noise_frac"),  ARGS)+1]); end
if "--aug_band_dropout" in ARGS; aug_band_dropout = parse(Float64, ARGS[findfirst(==("--aug_band_dropout"), ARGS)+1]); end
if "--alpha_drv_init"  in ARGS; alpha_drv_init  = parse(Float64, ARGS[findfirst(==("--alpha_drv_init"),  ARGS)+1]); end
if "--alpha_drv_min"   in ARGS; alpha_drv_min   = parse(Float64, ARGS[findfirst(==("--alpha_drv_min"),   ARGS)+1]); end
if "--alpha_drv_decay" in ARGS; alpha_drv_decay = parse(Float64, ARGS[findfirst(==("--alpha_drv_decay"), ARGS)+1]); end
if "--no_color"        in ARGS; no_color        = true; end
if "--no_drw"          in ARGS; no_drw          = true; end
if "--y_scale"         in ARGS; y_scale         = parse(Float64, ARGS[findfirst(==("--y_scale"),        ARGS)+1]); end
if "--target_tf"       in ARGS
    target_tf_arg = lowercase(ARGS[findfirst(==("--target_tf"), ARGS)+1])
    target_tf_arg in ("pure", "observed") || error("--target_tf must be pure or observed")
    target_tf = Symbol(target_tf_arg)
end
if "--skip_eval"       in ARGS; skip_eval       = true; end
if "--eval_only"       in ARGS; eval_only       = true; end
if "--stage1_epochs"   in ARGS; stage1_epochs   = parse(Int,     ARGS[findfirst(==("--stage1_epochs"),   ARGS)+1]); end
if "--stage2_epochs"   in ARGS; stage2_epochs   = parse(Int,     ARGS[findfirst(==("--stage2_epochs"),   ARGS)+1]); end
if "--stage1_train_frac" in ARGS; stage1_train_frac = parse(Float64, ARGS[findfirst(==("--stage1_train_frac"), ARGS)+1]); end
if "--stage2_obs_density_mode" in ARGS; stage2_obs_density_mode = normalize_optional_mode(ARGS[findfirst(==("--stage2_obs_density_mode"), ARGS)+1]); end
if "--val_obs_density_mode" in ARGS; val_obs_density_mode = normalize_optional_mode(ARGS[findfirst(==("--val_obs_density_mode"), ARGS)+1]); end
if "--eval_obs_density_mode" in ARGS; eval_obs_density_mode = normalize_optional_mode(ARGS[findfirst(==("--eval_obs_density_mode"), ARGS)+1]); end
if "--disable_autostop" in ARGS; disable_autostop = true; end
if "--autostop_metric" in ARGS
    autostop_metric = lowercase(ARGS[findfirst(==("--autostop_metric"), ARGS)+1])
    autostop_metric in ("w1", "loss") || error("--autostop_metric must be w1 or loss")
end
if "--band_weight" in ARGS
    band_weight_mode = lowercase(ARGS[findfirst(==("--band_weight"), ARGS)+1])
    band_weight_mode in ("none", "mean", "per_sample") || error("--band_weight must be none, mean, or per_sample")
end
if "--band_weight_clamp" in ARGS; band_weight_clamp = parse(Float64, ARGS[findfirst(==("--band_weight_clamp"), ARGS)+1]); end
if "--w1_weight"          in ARGS; w1_weight          = Float32(parse(Float64, ARGS[findfirst(==("--w1_weight"),          ARGS)+1])); end
if "--logtail_weight"     in ARGS; logtail_weight     = Float32(parse(Float64, ARGS[findfirst(==("--logtail_weight"),     ARGS)+1])); end
if "--logtail_eps"        in ARGS; logtail_eps        = Float32(parse(Float64, ARGS[findfirst(==("--logtail_eps"),        ARGS)+1])); end
if "--neg_penalty_weight" in ARGS; neg_penalty_weight = Float32(parse(Float64, ARGS[findfirst(==("--neg_penalty_weight"), ARGS)+1])); end

# ── Collect explicit flags (for config merging and supercomputer overrides) ─────
explicit_flags = Set(ARGS[i] for i in 1:length(ARGS) if startswith(ARGS[i], "--"))

# ── --local flag (apply after all other overrides so explicit flags always win) ─
local_mode = true
if "--local" in ARGS
    local_mode = parse(Bool, ARGS[findfirst(==("--local"), ARGS)+1])
end

if !local_mode
    # Supercomputer defaults — only override params not already set by explicit flags
    if "--batch_size"   ∉ explicit_flags; nBatch      = 256; end
    if "--max_channels" ∉ explicit_flags; maxChannels = 64;  end
    if length(ARGS) < 2 || startswith(ARGS[2], "--")
        # save_dir was not given as a positional arg — apply supercomputer default
        save_dir = joinpath(get(ENV, "DCNN2_SCRATCH", joinpath(@__DIR__, "../../scratch")), "rubin_models/")
    end
end

mkpath(save_dir)

# ── Derived constants ───────────────────────────────────────────────────────────
const nInputChannels = no_color ? 12 : 18  # 6 LC + 6 mask [+ 6 color]

# ── Config persistence ──────────────────────────────────────────────────────────
config_path = joinpath(save_dir, "training_config.jld2")

if !isnothing(resume_from)
    prior_config = joinpath(resume_from, "training_config.jld2")
    isfile(prior_config) || error(
        "Config file not found at $prior_config — cannot resume. " *
        "Ensure $resume_from contains a valid training run.")
    cfg = load(prior_config)
    haskey(cfg, "arch") || error("Cannot resume $resume_from: training config has no architecture identity")
    stored_arch = normalize_arch(cfg["arch"])
    if "--arch" in explicit_flags && arch != stored_arch
        error("Cannot resume $resume_from with architecture $arch; checkpoint architecture is $stored_arch")
    end
    get(cfg, "no_dual_head", false) &&
        error("Cannot resume retired single-head checkpoint in $resume_from")
    # Apply stored architecture/data values for params not explicitly overridden by CLI
    if "--max_channels"  ∉ explicit_flags; maxChannels  = cfg["maxChannels"];  end
    if "--nT"            ∉ explicit_flags; nT           = cfg["nT"];           end
    if "--t_max_days"    ∉ explicit_flags && haskey(cfg, "t_max_days"); t_max_days = cfg["t_max_days"]; end
    if "--dropout_rate"  ∉ explicit_flags; dropout_rate = cfg["dropout_rate"]; end
    if "--seed"          ∉ explicit_flags; seed         = cfg["seed"];         end
    if "--train_frac"    ∉ explicit_flags; trainFrac    = cfg["trainFrac"];    end
    if "--n_augment"     ∉ explicit_flags; n_augment    = cfg["n_augment"];    end
    if "--nT_out"        ∉ explicit_flags && haskey(cfg, "nT_out"); nT_out = cfg["nT_out"]; end
    if "--nT_neg"        ∉ explicit_flags && haskey(cfg, "nT_neg"); nT_neg = cfg["nT_neg"]; end
    if "--dt_out"        ∉ explicit_flags && haskey(cfg, "dt_out"); dt_out = cfg["dt_out"]; end
    arch = stored_arch
    if "--mse_weight"    ∉ explicit_flags && haskey(cfg, "mse_weight"); mse_weight = cfg["mse_weight"]; end
    if "--moment_mean"   ∉ explicit_flags && haskey(cfg, "moment_mean_weight"); moment_mean_weight = cfg["moment_mean_weight"]; end
    if "--moment_width"  ∉ explicit_flags && haskey(cfg, "moment_width_weight"); moment_width_weight = cfg["moment_width_weight"]; end
    if "--moment_skew"   ∉ explicit_flags && haskey(cfg, "moment_skew_weight"); moment_skew_weight = cfg["moment_skew_weight"]; end
    if "--target_tf"     ∉ explicit_flags && haskey(cfg, "target_tf"); target_tf = Symbol(cfg["target_tf"]); end
    if "--stage1_epochs" ∉ explicit_flags && haskey(cfg, "stage1_epochs"); stage1_epochs = cfg["stage1_epochs"]; end
    if "--stage2_epochs" ∉ explicit_flags && haskey(cfg, "stage2_epochs"); stage2_epochs = cfg["stage2_epochs"]; end
    if "--stage1_train_frac" ∉ explicit_flags && haskey(cfg, "stage1_train_frac"); stage1_train_frac = cfg["stage1_train_frac"]; end
    if "--stage2_obs_density_mode" ∉ explicit_flags && haskey(cfg, "stage2_obs_density_mode"); stage2_obs_density_mode = cfg["stage2_obs_density_mode"]; end
    if "--val_obs_density_mode" ∉ explicit_flags && haskey(cfg, "val_obs_density_mode"); val_obs_density_mode = cfg["val_obs_density_mode"]; end
    if "--eval_obs_density_mode" ∉ explicit_flags && haskey(cfg, "eval_obs_density_mode"); eval_obs_density_mode = cfg["eval_obs_density_mode"]; end
    if "--disable_autostop" ∉ explicit_flags && haskey(cfg, "disable_autostop"); disable_autostop = cfg["disable_autostop"]; end
    if "--autostop_metric" ∉ explicit_flags && haskey(cfg, "autostop_metric"); autostop_metric = cfg["autostop_metric"]; end
    # Regularisation must survive a resume: silently dropping weight decay or augmentation
    # halfway through a run would change what is being trained, not just how long.
    if "--weight_decay" ∉ explicit_flags && haskey(cfg, "weight_decay"); weight_decay = cfg["weight_decay"]; end
    if "--aug_noise_frac" ∉ explicit_flags && haskey(cfg, "aug_noise_frac"); aug_noise_frac = cfg["aug_noise_frac"]; end
    if "--aug_band_dropout" ∉ explicit_flags && haskey(cfg, "aug_band_dropout"); aug_band_dropout = cfg["aug_band_dropout"]; end
    # A config predating the band-weight feature provably trained with no weighting,
    # so fall back to "none" rather than letting it inherit the new default.
    if "--band_weight" ∉ explicit_flags
        band_weight_mode = get(cfg, "band_weight_mode", "none")
    end
    if "--band_weight_clamp" ∉ explicit_flags && haskey(cfg, "band_weight_clamp"); band_weight_clamp = cfg["band_weight_clamp"]; end
    # A config predating these loss terms provably trained with them off, so fall
    # back to 0 rather than letting a resume inherit the new nonzero defaults
    # (same pattern as band_weight above).
    if "--w1_weight"          ∉ explicit_flags; w1_weight          = get(cfg, "w1_weight", 0.0); end
    if "--logtail_weight"     ∉ explicit_flags; logtail_weight     = get(cfg, "logtail_weight", 0.0); end
    if "--logtail_eps"        ∉ explicit_flags; logtail_eps        = get(cfg, "logtail_eps", 1e-2); end
    if "--neg_penalty_weight" ∉ explicit_flags; neg_penalty_weight = get(cfg, "neg_penalty_weight", 0.0); end
    println("Loaded config from $prior_config")
    println("  Architecture: maxChannels=$maxChannels, nT=$nT, dropout_rate=$dropout_rate")
end

if no_drw && n_augment != 1
    println("--no_drw set: overriding n_augment=$n_augment → 1 because linear gap-fill has no stochastic augmentation")
    n_augment = 1
end
target_tf in (:pure, :observed) || error("target_tf must be :pure or :observed (got $target_tf)")
if stage1_epochs < 0 || stage2_epochs < 0
    error("stage1_epochs and stage2_epochs must be >= 0")
end
staged_training = stage1_epochs > 0 || stage2_epochs > 0
if staged_training && !(stage1_epochs > 0 && stage2_epochs > 0)
    error("Staged training requires both --stage1_epochs and --stage2_epochs to be > 0")
end
if !(0.0 < stage1_train_frac <= 1.0)
    error("stage1_train_frac must lie in (0, 1]")
end
effective_eval_obs_density_mode = eval_obs_density_mode == "" ? val_obs_density_mode : eval_obs_density_mode

if isnothing(resume_from)
    jldsave(config_path;
        maxChannels     = maxChannels,
        nT              = nT,
        t_max_days      = t_max_days,
        nInputChannels  = nInputChannels,
        nOutputChannels = nOutputChannels,
        dropout_rate    = dropout_rate,
        seed            = seed,
        trainFrac       = trainFrac,
        n_augment       = n_augment,
        maxEpochs       = maxEpochs,
        nEnsemble       = nEnsemble,
        nBatch          = nBatch,
        learningRate    = learningRate,
        λ_tv_init       = λ_tv_init,
        λ_curv_init     = λ_curv_init,
        decay           = decay,
        autostopMemory  = autostopMemory,
        autostopExtend  = autostopExtend,
        autostopRounds  = autostopRounds,
        autostop_min_delta = autostop_min_delta,
        weight_decay     = weight_decay,
        aug_noise_frac   = aug_noise_frac,
        aug_band_dropout = aug_band_dropout,
        nT_out          = nT_out,
        nT_neg          = nT_neg,
        dt_out          = dt_out,
        support_weight  = support_weight,
        zero_weight     = zero_weight,
        arch            = arch,
        mse_weight      = mse_weight,
        moment_mean_weight  = moment_mean_weight,
        moment_width_weight = moment_width_weight,
        moment_skew_weight  = moment_skew_weight,
        alpha_drv_init  = alpha_drv_init,
        alpha_drv_min   = alpha_drv_min,
        alpha_drv_decay = alpha_drv_decay,
        no_dual_head    = false,
        no_drw          = no_drw,
        target_tf       = string(target_tf),
        y_scale         = y_scale,
        stage1_epochs   = stage1_epochs,
        stage2_epochs   = stage2_epochs,
        stage1_train_frac = stage1_train_frac,
        stage2_obs_density_mode = stage2_obs_density_mode,
        val_obs_density_mode = val_obs_density_mode,
        eval_obs_density_mode = effective_eval_obs_density_mode,
        disable_autostop = disable_autostop,
        autostop_metric = autostop_metric,
        band_weight_mode = band_weight_mode,
        band_weight_clamp = band_weight_clamp,
        w1_weight = w1_weight,
        logtail_weight = logtail_weight,
        logtail_eps = logtail_eps,
        neg_penalty_weight = neg_penalty_weight)
    println("Config saved → $config_path")
end

println("=" ^ 60)
println("Rubin/LSST 6-band CNN Training")
if !local_mode
    println("[SUPERCOMPUTER MODE]  (--local false)")
end
println("=" ^ 60)
println("  Dataset:          $rubin_path")
println("  Save dir:         $save_dir")
println("  Gap fill:         " *
        (isnothing(drw_cache) ?
            (no_drw ? "linear interpolation (fast, --no_drw)"
                    : "live DRW conditional sampling via PythonCall") :
            "DRW cache → $drw_cache"))
println("  nT:               $nT")
println("  t_max_days:       $t_max_days")
println("  nT_out:           $nT_out  (dt_out=$(dt_out)d, nT_neg=$nT_neg, range=[$(round(-nT_neg*dt_out,digits=1)), $(round((nT_out-nT_neg-1)*dt_out,digits=1))]d)")
println("  Input channels:   $nInputChannels  (6 LC + 6 mask)")
println("  Output channels:  $nOutputChannels (6 TF bands)")
println("  architecture:     $arch")
println("  maxChannels:      $maxChannels")
println("  dropout_rate:     $dropout_rate")
println("  weight_decay:     $weight_decay  ($(weight_decay > 0 ? "AdamW" : "Adam"))")
println("  augmentation:     noise_frac=$aug_noise_frac  band_dropout=$aug_band_dropout")
println("  nBatch:           $nBatch")
println("  nEnsemble:        $nEnsemble")
println("  n_augment:        $n_augment")
println("  target_tf:        $target_tf")
println("  maxEpochs:        $maxEpochs")
println("  learningRate:     $learningRate")
println("  trainFrac:        $trainFrac")
println("  λ_tv_init:        $λ_tv_init")
println("  λ_curv_init:      $λ_curv_init")
println("  support_weight:   $support_weight")
println("  zero_weight:      $zero_weight")
println("  mse_weight:       $mse_weight")
println("  band_weight:      $band_weight_mode  (clamp=$band_weight_clamp)")
println("  moment weights:   mean=$moment_mean_weight  width=$moment_width_weight  skew=$moment_skew_weight")
println("  new terms:        w1=$w1_weight  logtail=$logtail_weight (ε=$logtail_eps)  negpen=$neg_penalty_weight")
println("  decay:            $decay")
println("  autostop:         patience=$autostopMemory, +$autostopExtend epochs per LR halving, $autostopRounds rounds, min_delta=$autostop_min_delta")
println("  seed:             $seed")
if !isnothing(resume_from)
    println("  resume_from:      $resume_from")
    println("  member_start:     $member_start")
end
println("  dual_head:        true  (α_drv: $alpha_drv_init → $alpha_drv_min, decay $alpha_drv_decay)")
println("  skip_eval:        $skip_eval")
println("  eval_only:        $eval_only")
println("  autostop:         $(!disable_autostop)  (metric: $autostop_metric)")
if staged_training
    println("  stage schedule:   stage1=$stage1_epochs epochs on $(round(stage1_train_frac * 100, digits=1))% mixed-train subset; stage2=$stage2_epochs epochs on mode=`$(stage2_obs_density_mode)`")
    println("  val mode:         $(val_obs_density_mode == "" ? "all" : val_obs_density_mode)")
    println("  eval mode:        $(effective_eval_obs_density_mode == "" ? "all" : effective_eval_obs_density_mode)")
end
println("=" ^ 60)
println()

# ── Load data ──────────────────────────────────────────────────────────────────

println("Loading and preparing data...")
train, test = loadRubinData(rubin_path;
    nT        = nT,
    t_max_days = t_max_days,
    n_augment = n_augment,
    trainFrac = trainFrac,
    shuffle   = true,
    seed      = seed,
    drw_cache = drw_cache,
    use_drw   = !no_drw,
    nT_out    = nT_out,
    nT_neg    = nT_neg,
    dt_out    = dt_out,
    use_color = !no_color,
    y_scale   = y_scale,
    target_tf = target_tf)

trainX, trainY, trainYdrv = train
testX,  testY,  testYdrv  = test

sample_ids = discover_sample_ids(rubin_path)
sample_modes = read_sample_obs_density_modes(rubin_path, sample_ids)
train_sample_positions, test_sample_positions = compute_split_sample_orders(
    length(sample_ids); trainFrac=trainFrac, shuffle=true, seed=seed
)
train_sample_ids = sample_ids[train_sample_positions]
test_sample_ids = sample_ids[test_sample_positions]
train_sample_modes = sample_modes[train_sample_positions]
test_sample_modes = sample_modes[test_sample_positions]

println()
println("Obs-density split summary:")
describe_mode_counts("train samples", train_sample_modes)
describe_mode_counts("test samples", test_sample_modes)

@assert size(trainX, 1) == nT              "nT mismatch: got $(size(trainX,1)), expected $nT"
@assert size(trainX, 2) == nInputChannels  "Input channel mismatch: $(size(trainX,2)) vs $nInputChannels"
@assert size(trainY, 1) == nT_out          "nT_out mismatch: got $(size(trainY,1)), expected $nT_out"
@assert size(trainY, 2) == nOutputChannels "Output channel mismatch: $(size(trainY,2)) vs $nOutputChannels"
@assert size(trainYdrv, 1) == nT           "Y_drv nT mismatch: $(size(trainYdrv,1)) vs $nT"
@assert size(trainYdrv, 2) in (1, 2)       "Y_drv channel mismatch: $(size(trainYdrv,2)) vs 1 (fixed span) or 2 (variable span: driving + validity)"

println()
println("Shape checks passed:")
println("  trainX:    $(size(trainX))   trainY: $(size(trainY))   trainYdrv: $(size(trainYdrv))")
println("  testX:     $(size(testX))    testY:  $(size(testY))    testYdrv:  $(size(testYdrv))")

mask_frac = mean(trainX[:, 7:12, :])
println("  Mask channel mean: $(round(mask_frac * 100, digits=1))% ones  (expect ~5–6%)")

tf_sums = [mean(sum(trainY[:, b, :], dims=1)) for b in 1:nOutputChannels]
tf_sum_ratios = (isfinite(tf_sums[1]) && abs(tf_sums[1]) > 1e-10) ?
    tf_sums ./ tf_sums[1] : fill(NaN, length(tf_sums))
println("  TF sum per band (u band expect ≈ $(round(y_scale, digits=1)); ratios preserved): $(round.(tf_sums, digits=1))")
println("  TF sum ratios vs u: $(round.(tf_sum_ratios, digits=3))")

# ── Fixed per-band loss weights (:mean mode) ─────────────────────────────────
# w_b = (S̄_u / S̄_b)² restores gradient balance across bands without touching
# the targets — reuses tf_sums (S̄_b, the training-set mean per-sample band
# sum) computed just above. Constant for the whole run; :per_sample instead
# recomputes weights from each batch's true y inside the loss (see DCNN.jl).
band_weights_arr = nothing
if band_weight_mode == "mean"
    band_weights_vec = Float32.((tf_sums[1] ./ tf_sums) .^ 2)
    println("  Band weights (mean mode, vs u): $(round.(band_weights_vec, sigdigits=4))")
    band_weights_arr = reshape(band_weights_vec, 1, nOutputChannels, 1)
end
println()

stage1_sample_keep = fill(true, length(train_sample_ids))
if staged_training && stage1_train_frac < 1.0
    rng_stage1 = MersenneTwister(seed + 2026)
    n_keep = max(1, floor(Int, length(train_sample_ids) * stage1_train_frac))
    keep_positions = sort(Random.shuffle(rng_stage1, collect(1:length(train_sample_ids)))[1:n_keep])
    stage1_sample_keep .= false
    stage1_sample_keep[keep_positions] .= true
end
stage2_sample_keep = stage2_obs_density_mode == "" ?
    fill(true, length(train_sample_ids)) :
    [mode == stage2_obs_density_mode for mode in train_sample_modes]
val_sample_keep = val_obs_density_mode == "" ?
    fill(true, length(test_sample_ids)) :
    [mode == val_obs_density_mode for mode in test_sample_modes]
eval_sample_keep = effective_eval_obs_density_mode == "" ?
    fill(true, length(test_sample_ids)) :
    [mode == effective_eval_obs_density_mode for mode in test_sample_modes]

stage1_train_idx = expand_sample_keep(stage1_sample_keep, n_augment)
stage2_train_idx = expand_sample_keep(stage2_sample_keep, n_augment)
val_idx = expand_sample_keep(val_sample_keep, n_augment)
eval_idx = expand_sample_keep(eval_sample_keep, n_augment)

isempty(stage1_train_idx) && error("Stage-1 training subset is empty")
isempty(stage2_train_idx) && staged_training && error("Stage-2 training subset is empty for obs-density mode `$(stage2_obs_density_mode)`")
isempty(val_idx) && error("Validation subset is empty for obs-density mode `$(val_obs_density_mode)`")
isempty(eval_idx) && error("Evaluation subset is empty for obs-density mode `$(effective_eval_obs_density_mode)`")

train_stage1 = subset_triplet(trainX, trainY, trainYdrv, stage1_train_idx)
train_stage2 = subset_triplet(trainX, trainY, trainYdrv, stage2_train_idx)
val_data = subset_triplet(testX, testY, testYdrv, val_idx)
eval_data = subset_pair(testX, testY, eval_idx)

println("Subset sizes:")
println("  Stage 1 train: $(size(train_stage1[1], 3)) augmentations from $(count(identity, stage1_sample_keep)) physical samples")
println("  Stage 2 train: $(size(train_stage2[1], 3)) augmentations from $(count(identity, stage2_sample_keep)) physical samples")
println("  Validation:    $(size(val_data[1], 3)) augmentations from $(count(identity, val_sample_keep)) physical samples")
println("  Eval:          $(size(eval_data[1], 3)) augmentations from $(count(identity, eval_sample_keep)) physical samples")

if !eval_only
    jldopen(config_path, "a") do f
        f["split/sample_ids_sorted"] = sample_ids
        f["split/train_sample_ids"] = train_sample_ids
        f["split/test_sample_ids"] = test_sample_ids
        f["split/train_obs_density_modes"] = train_sample_modes
        f["split/test_obs_density_modes"] = test_sample_modes
        f["split/stage1_train_sample_ids"] = train_sample_ids[stage1_sample_keep]
        f["split/stage2_train_sample_ids"] = train_sample_ids[stage2_sample_keep]
        f["split/validation_sample_ids"] = test_sample_ids[val_sample_keep]
        f["split/eval_sample_ids"] = test_sample_ids[eval_sample_keep]
        f["split/stage1_train_sample_keep"] = stage1_sample_keep
        f["split/stage2_train_sample_keep"] = stage2_sample_keep
        f["split/validation_sample_keep"] = val_sample_keep
        f["split/eval_sample_keep"] = eval_sample_keep
    end
end

# ── GPU (optional) ─────────────────────────────────────────────────────────────
# Data stays on CPU; trainModel_dual! transfers batches to GPU as needed.

if CUDA.functional()
    println("GPU available — batches will be transferred per-step by trainModel_dual!")
else
    println("No GPU detected — training on CPU")
end

# ── Train ensemble (or eval-only discovery) ────────────────────────────────────

input_shape = (nT, nInputChannels, nBatch)
model_paths = String[]

function run_training_stage!(model, member_dir::String, stage_name::String,
                             train_data, val_data, stage_epochs::Int, ensemble_idx::Int;
                             use_autostop::Bool)
    stage_dir = isempty(stage_name) ? member_dir : joinpath(member_dir, stage_name)
    stage_suffix = isempty(stage_name) ? "" : " ($stage_name)"
    mkpath(stage_dir)
    w1_metrics_ref = Ref{Any}(nothing)
    model, losses = trainModel_dual!(model,
            train_data, val_data;
            epochs          = stage_epochs,
            batchsize       = nBatch,
            learningRate    = learningRate,
            maxChannels     = maxChannels,
            nOutputChannels = nOutputChannels,
            dropout_rate    = dropout_rate,
            nT_out          = nT_out,
            support_weight  = support_weight,
            zero_weight     = zero_weight,
            mse_weight      = Float32(mse_weight),
            band_weight_mode  = Symbol(band_weight_mode),
            band_weights      = band_weights_arr,
            band_weight_clamp = Float32(band_weight_clamp),
            moment_mean_weight  = Float32(moment_mean_weight),
            moment_width_weight = Float32(moment_width_weight),
            moment_skew_weight  = Float32(moment_skew_weight),
            w1_weight           = Float32(w1_weight),
            logtail_weight      = Float32(logtail_weight),
            logtail_eps         = Float32(logtail_eps),
            neg_penalty_weight  = Float32(neg_penalty_weight),
            λ_tv_init       = λ_tv_init,
            λ_curv_init     = λ_curv_init,
            decay           = decay,
            α_drv_init      = Float32(alpha_drv_init),
            α_drv_min       = Float32(alpha_drv_min),
            α_drv_decay     = Float32(alpha_drv_decay),
            dt_out          = Float32(dt_out),
            nT_neg          = nT_neg,
            arch            = arch,
            autostop        = use_autostop,
            autostopMemory  = autostopMemory,
            autostopExtend  = autostopExtend,
            autostopRounds  = autostopRounds,
            autostop_min_delta = autostop_min_delta,
            weight_decay     = weight_decay,
            aug_noise_frac   = aug_noise_frac,
            aug_band_dropout = aug_band_dropout,
            aug_n_bands      = nOutputChannels,
            autostop_metric = autostop_metric,
            saveDir         = stage_dir * "/",
            title           = "Rubin 6-band dual-head member $ensemble_idx/$nEnsemble$stage_suffix",
            w1_metrics_ref  = w1_metrics_ref)
    return model, losses, w1_metrics_ref[], stage_dir
end

if eval_only
    println("\nEval-only mode: discovering models in $save_dir")
    model_dirs = sort(filter(d -> isdir(joinpath(save_dir, d)) && startswith(d, "member_"),
                             readdir(save_dir)))
    for d in model_dirs
        fp = joinpath(save_dir, d, "model_final.jld2")
        if isfile(fp)
            push!(model_paths, fp)
            println("  Found: $fp")
        end
    end
    isempty(model_paths) && error("No model_final.jld2 files found in $save_dir")
    println("  Total models found: $(length(model_paths))\n")
else
    for i in member_start:nEnsemble
        println("\n" * "─" ^ 50)
        println("Training ensemble member $i / $nEnsemble")
        println("─" ^ 50)

        member_dir = joinpath(save_dir, "member_$(lpad(i, 3, '0'))")
        mkpath(member_dir)
        final_path = joinpath(member_dir, "model_final.jld2")

        if !isnothing(resume_from)
            final_p = joinpath(resume_from, "member_$(lpad(i, 3, '0'))", "model_final.jld2")
            ckpt_p  = joinpath(resume_from, "member_$(lpad(i, 3, '0'))", "model_autostop_checkpoint.jld2")
            if isfile(final_p)
                model = load_dual_head(input_shape; maxChannels=maxChannels,
                        dropout_rate=dropout_rate, nOutputChannels=nOutputChannels,
                        nT_out=nT_out, arch=arch, fname=final_p)
                println("  Resuming from model_final.jld2")
            elseif isfile(ckpt_p)
                model = load_dual_head(input_shape; maxChannels=maxChannels,
                        dropout_rate=dropout_rate, nOutputChannels=nOutputChannels,
                        nT_out=nT_out, arch=arch, fname=ckpt_p)
                println("  Resuming from autostop checkpoint")
            else
                error("No checkpoint found for member $i in $resume_from")
            end
        else
            Random.seed!(i * 7919)
            model = build_dual_head_model(input_shape; arch=arch, maxChannels=maxChannels,
                    nOutputChannels=nOutputChannels, dropout_rate=dropout_rate, nT_out=nT_out)
        end

        stage1_losses = nothing
        stage2_losses = nothing
        stage1_w1 = nothing
        stage2_w1 = nothing

        if staged_training
            model, stage1_losses, stage1_w1, stage1_dir = run_training_stage!(
                model, member_dir, "stage1", train_stage1, val_data, stage1_epochs, i;
                use_autostop=!disable_autostop
            )
            stage1_final_path = joinpath(stage1_dir, "model_final.jld2")
            model = cpu(model)
            save_dual_head(model; fname=stage1_final_path)

            model, stage2_losses, stage2_w1, stage2_dir = run_training_stage!(
                model, member_dir, "stage2", train_stage2, val_data, stage2_epochs, i;
                use_autostop=!disable_autostop
            )
            model = cpu(model)
            stage2_final_path = joinpath(stage2_dir, "model_final.jld2")
            save_dual_head(model; fname=stage2_final_path)

            losses = hcat(stage1_losses, stage2_losses[:, 2:end])
            w1_metrics = concat_stage_metric(stage1_w1, stage2_w1)
        else
            model, losses, w1_metrics, _ = run_training_stage!(
                model, member_dir, "", (trainX, trainY, trainYdrv), val_data, maxEpochs, i;
                use_autostop=!disable_autostop
            )
            model = cpu(model)
        end

        save_dual_head(model; fname=final_path)
        push!(model_paths, final_path)

        println("  Member $i saved → $final_path")
        println("  Final losses — train: $(round(losses[1,end], sigdigits=4)), " *
                "val: $(round(losses[2,end], sigdigits=4))")
        if !isnothing(w1_metrics)
            println("  Final W1 [days] — train: $(round(w1_metrics[1,end], sigdigits=4)), " *
                    "val: $(round(w1_metrics[2,end], sigdigits=4))")
        end
        GC.gc()

        loss_path = joinpath(member_dir, "losses.jld2")
        if staged_training
            save_loss_bundle(joinpath(member_dir, "losses_stage1.jld2"), stage1_losses, stage1_w1;
                epochs=collect(0:size(stage1_losses, 2)-1),
                train_sample_ids=train_sample_ids[stage1_sample_keep],
                val_sample_ids=test_sample_ids[val_sample_keep])
            save_loss_bundle(joinpath(member_dir, "losses_stage2.jld2"), stage2_losses, stage2_w1;
                epochs=collect(0:size(stage2_losses, 2)-1),
                train_sample_ids=train_sample_ids[stage2_sample_keep],
                val_sample_ids=test_sample_ids[val_sample_keep])
            save_loss_bundle(loss_path, losses, w1_metrics;
                epochs=collect(0:size(losses, 2)-1),
                stage_schedule=true,
                stage1_losses=stage1_losses,
                stage2_losses=stage2_losses,
                stage1_w1=stage1_w1,
                stage2_w1=stage2_w1,
                stage_boundary_epoch=stage1_epochs,
                stage1_train_sample_ids=train_sample_ids[stage1_sample_keep],
                stage2_train_sample_ids=train_sample_ids[stage2_sample_keep],
                validation_sample_ids=test_sample_ids[val_sample_keep])
        else
            save_loss_bundle(loss_path, losses, w1_metrics;
                epochs=collect(0:size(losses, 2)-1))
        end
    end
end

# ── Ensemble evaluation ────────────────────────────────────────────────────────

if !skip_eval
    println("\n" * "=" ^ 60)
    println("Ensemble evaluation on test set")
    println("=" ^ 60)

    testX_cpu = cpu(eval_data[1])
    testY_cpu = cpu(eval_data[2])

    # Load each member onto GPU (if available) and wrap as CPU-in / CPU-out callable
    # so ensemblePredict doesn't need to know about GPU.
    eval_dev = CUDA.functional() ? gpu : identity
    # Wrap each dual-head model: GPU inference, TF output only
    loaded_models = [
            let m = load_dual_head(input_shape; maxChannels=maxChannels,
                                    dropout_rate=dropout_rate,
                                    nOutputChannels=nOutputChannels, nT_out=nT_out,
                                    arch=arch, fname=p) |> eval_dev
                x -> predict_tf(m, x |> eval_dev) |> cpu
            end
            for p in model_paths
    ]

    # partial=false avoids a partial last batch (predTmp shape mismatch when 6000 % nBatch ≠ 0)
    predictions, σs, lowers, uppers = ensemblePredict(
        loaded_models, (testX_cpu, testY_cpu),
        nBatch, nT_out, nOutputChannels;
        maxChannels = maxChannels,
        partial     = false)

    pred_n     = size(predictions, 3)   # may be < n_test when partial=false drops last batch
    testY_eval = testY_cpu[:, :, 1:pred_n]

    band_names = ["u", "g", "r", "i", "z", "y"]
    for b in 1:nOutputChannels
        mse = mean((predictions[:, b, :] .- testY_eval[:, b, :]) .^ 2)
        println("  $(band_names[b])-band MSE: $(round(mse, sigdigits=4))")
    end

    results_path = joinpath(save_dir, "ensemble_predictions.jld2")
    jldsave(results_path;
        predictions = predictions,
        sigmas      = σs,
        lowers      = lowers,
        uppers      = uppers,
        testY       = testY_eval,
        model_paths = model_paths)

    println("\nEnsemble predictions saved → $results_path")
end

println("Done.")
