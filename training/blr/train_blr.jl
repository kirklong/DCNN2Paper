#!/usr/bin/env julia

module BLRTraining

using CUDA
using Flux
using HDF5
using JLD2
using Printf
using Random
using Statistics
using UnicodePlots: gridplot, lineplot

include(joinpath(@__DIR__, "../../src/blr/blr_common.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_campaigns.jl"))
include(joinpath(@__DIR__, "../../src/blr/load_blr_data.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_losses.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_augment.jl"))
using .BLRCommon
using .BLRData
using .BLRLosses
using .BLRLosses.BLRModel
using .BLRAugment

export TrainingConfig, train_blr, validation_w1, parse_training_args

Base.@kwdef struct TrainingConfig
    data::String
    save_dir::String = joinpath(@__DIR__, "../../models/blr/default_run")
    n_ensemble::Int = 1
    member_start::Int = 1
    max_epochs::Int = 150
    batch_size::Int = 8
    max_channels::Int = 16
    velocity_rank::Int = 12
    head_type::String = "conditional2d"
    head_features::Int = 8
    head_blocks::Int = 2
    dropout_rate::Float32 = 0.1f0
    learning_rate::Float32 = 3f-4
    weight_decay::Float32 = 0f0
    seed::Int = 42
    use_gpu::Bool = false
    nT_neg::Int = 8
    w1_weight::Float32 = 0.2f0
    logtail_weight::Float32 = 0.1f0
    neg_penalty_weight::Float32 = 1f0
    lambda_tv_t::Float32 = 0.05f0
    lambda_curv_t::Float32 = 0.005f0
    lambda_tv_v::Float32 = 0.05f0
    lambda_curv_v::Float32 = 0.005f0
    moment_scale::Float32 = 1f0
    contrast_weight::Float32 = 0f0
    variance_floor_weight::Float32 = 0f0
    variance_floor_ratio::Float32 = 0.3f0
    covariance_floor_weight::Float32 = 0f0
    covariance_floor_ratio::Float32 = 0.5f0
    image_l1_weight::Float32 = 0f0
    image_nmse_weight::Float32 = 0f0
    lag_marginal_nmse_weight::Float32 = 0f0
    lag_marginal_w1_weight::Float32 = 0f0
    gradient_match_weight::Float32 = 0f0
    curvature_match_weight::Float32 = 0f0
    lag_pretrain_epochs::Int = 0
    velocity_warmup_epochs::Int = 0
    lag_guard_tolerance::Float32 = 0f0
    alpha_drv_init::Float32 = 1f0
    alpha_drv_min::Float32 = 0.1f0
    alpha_drv_decay::Float32 = 0.95f0
    aug_noise_frac::Float32 = 0f0
    aug_epoch_dropout::Float32 = 0f0
    aug_vel_dropout::Float32 = 0f0
    autostop_min_delta::Float64 = 0.01
    autostop_patience::Int = 15
    skip_check::Bool = false
end

_config_namedtuple(c::TrainingConfig) = NamedTuple{fieldnames(TrainingConfig)}(
    Tuple(getfield(c, name) for name in fieldnames(TrainingConfig)))

function _device(use_gpu::Bool)
    if use_gpu
        CUDA.functional() || error("--gpu requested, but CUDA is not functional")
        return Flux.gpu
    end
    return identity
end

function _cache_shapes(path)
    h5open(path, "r") do f
        return (nT=size(f["X"], 1), n_input=size(f["X"], 2),
                n_samples=size(f["X"], 3), nT_out=size(f["Y_tf"], 1),
                n_velocity=size(f["Y_tf"], 2))
    end
end

function _startup_check(config::TrainingConfig, resident::ResidentBLRData)
    config.head_type == "conditional2d" ||
        error("unsupported BLR head_type \"$(config.head_type)\"; expected \"conditional2d\"")
    config.lag_pretrain_epochs >= 0 || error("lag_pretrain_epochs must be nonnegative")
    config.velocity_warmup_epochs >= 0 || error("velocity_warmup_epochs must be nonnegative")
    config.lag_pretrain_epochs + config.velocity_warmup_epochs < config.max_epochs ||
        error("max_epochs must leave at least one joint fine-tuning epoch")
    config.lag_guard_tolerance >= 0 || error("lag_guard_tolerance must be nonnegative")
    if config.lag_pretrain_epochs > 0 || config.velocity_warmup_epochs > 0
        config.lag_marginal_nmse_weight > 0 ||
            error("staged training requires a positive lag_marginal_nmse_weight")
    end
    config.velocity_warmup_epochs == 0 || config.lag_pretrain_epochs > 0 ||
        error("velocity warm-up requires at least one lag-pretraining epoch")
    metadata = cache_metadata(config.data; verify_source=false)
    shapes = _cache_shapes(config.data)
    shapes.n_input == N_INPUT || error("Cache has $(shapes.n_input), expected $N_INPUT input channels")
    shapes.n_velocity == N_V || error("Cache has $(shapes.n_velocity), expected $N_V velocities")
    metadata.n_observations == shapes.n_samples || error("Cache metadata/sample mismatch")
    train_ids = resident.train.source_indices
    validation_ids = resident.validation.source_indices
    test_ids = resident.test_indices
    isempty(train_ids) && error("Training split is empty")
    isempty(validation_ids) && error("Validation split is empty")

    tf_ids, split_codes = h5open(config.data, "r") do f
        read(f["tf_id"]), read(f["split_code"])
    end
    for tf_id in unique(tf_ids)
        length(unique(split_codes[tf_ids .== tf_id])) == 1 ||
            error("Physical tf_id=$tf_id leaks across splits")
    end

    if config.skip_check
        println("NORMALIZATION ALARM BLOCK skipped by --skip_check")
    else
        channel_mass = zeros(Float64, N_V)
        mask_sum = 0.0
        mask_count = 0
        for (x, y, _) in each_blr_batch(resident.train;
                                        batch_size=config.batch_size)
            all(isapprox.(vec(sum(y; dims=(1, 2))), Y_SCALE; rtol=2f-5)) ||
                error("A training target is not globally normalized")
            channel_mass .+= vec(sum(y; dims=(1, 3)))
            mask_sum += sum(@view x[:, SPEC_MASK_CH, :])
            mask_count += size(x, 1) * size(x, 3)
        end
        ratio = channel_mass ./ max(mean(channel_mass), eps())
        mask_coverage = mask_sum / mask_count
        println("NORMALIZATION ALARM BLOCK")
        println("  per-velocity target mass / mean = ", round.(ratio; digits=3))
        println("  spectroscopy mask coverage = ", round(mask_coverage; digits=4))
    end
    println("  split rows train/validation/test = ",
            (length(train_ids), length(validation_ids), length(test_ids)))
    flush(stdout)
    return shapes, train_ids, validation_ids, test_ids
end

function _validation_w1(model, batches; use_gpu::Bool=false, split_name="validation")
    to_device = _device(use_gpu)
    Flux.testmode!(model)
    weighted_sum = 0.0
    count = 0
    for (x, y, _) in batches
        x_device, y_device = to_device(x), to_device(y)
        prediction = predict_blr_tf(model, x_device)
        metric = blr_w1_massweighted(prediction, y_device; dt_out=1)
        n = size(y, 3)
        weighted_sum += Float64(Flux.cpu(metric)) * n
        count += n
    end
    count > 0 || error("Cannot evaluate an empty $split_name split")
    return weighted_sum / count
end

function validation_w1(model, split::ResidentBLRSplit;
                       batch_size::Int=8, use_gpu::Bool=false)
    return _validation_w1(model, each_blr_batch(split; batch_size=batch_size);
                          use_gpu=use_gpu)
end

function validation_w1(model, cache_path::AbstractString;
                       batch_size::Int=8, use_gpu::Bool=false, split::Symbol=:validation)
    batches = each_blr_batch(cache_path, split; batch_size=batch_size)
    return _validation_w1(model, batches; use_gpu=use_gpu, split_name=String(split))
end

function _loss_options(config::TrainingConfig)
    return (
        nT_neg=config.nT_neg,
        w1_weight=config.w1_weight,
        logtail_weight=config.logtail_weight,
        neg_penalty_weight=config.neg_penalty_weight,
        lambda_tv_t_init=config.lambda_tv_t,
        lambda_curv_t_init=config.lambda_curv_t,
        lambda_tv_v_init=config.lambda_tv_v,
        lambda_curv_v_init=config.lambda_curv_v,
        moment_scale=config.moment_scale,
        contrast_weight=config.contrast_weight,
        variance_floor_weight=config.variance_floor_weight,
        variance_floor_ratio=config.variance_floor_ratio,
        covariance_floor_weight=config.covariance_floor_weight,
        covariance_floor_ratio=config.covariance_floor_ratio,
        image_l1_weight=config.image_l1_weight,
        image_nmse_weight=config.image_nmse_weight,
        lag_marginal_nmse_weight=config.lag_marginal_nmse_weight,
        lag_marginal_w1_weight=config.lag_marginal_w1_weight,
        gradient_match_weight=config.gradient_match_weight,
        curvature_match_weight=config.curvature_match_weight,
        alpha_drv_init=config.alpha_drv_init,
        alpha_drv_min=config.alpha_drv_min,
        alpha_drv_decay=config.alpha_drv_decay,
    )
end

function _training_phase(config::TrainingConfig, epoch::Int)
    epoch <= config.lag_pretrain_epochs && return :lag_pretrain
    epoch <= config.lag_pretrain_epochs + config.velocity_warmup_epochs &&
        return :velocity_warmup
    return :joint
end

_phase_label(phase::Symbol) = replace(String(phase), "_" => " ")

function _conditional_velocity_state(optimizer_state)
    head = optimizer_state.tf_decoder.out_head
    return (head.velocity_projection, head.velocity_refinement, head.velocity_output)
end

"""Apply phase-specific parameter freezing to the optimiser tree."""
function _set_training_phase!(optimizer_state, config::TrainingConfig, phase::Symbol)
    if phase == :lag_pretrain
        Flux.thaw!(optimizer_state)
        foreach(Flux.freeze!, _conditional_velocity_state(optimizer_state))
    elseif phase == :velocity_warmup
        Flux.freeze!(optimizer_state)
        foreach(Flux.thaw!, _conditional_velocity_state(optimizer_state))
    elseif phase == :joint
        Flux.thaw!(optimizer_state)
    else
        error("Unknown training phase: $phase")
    end
    return optimizer_state
end

"""Protect BatchNorm/dropout state in branches frozen during staged training."""
function _set_phase_model_mode!(model, config::TrainingConfig, phase::Symbol)
    Flux.trainmode!(model)
    head = model.tf_decoder.out_head
    if phase == :lag_pretrain
        Flux.testmode!(head.velocity_projection)
        Flux.testmode!(head.velocity_refinement)
        Flux.testmode!(head.velocity_output)
    elseif phase == :velocity_warmup
        Flux.testmode!(model)
        Flux.trainmode!(head.velocity_projection)
        Flux.trainmode!(head.velocity_refinement)
        Flux.trainmode!(head.velocity_output)
    end
    return model
end

function _lag_objective(prediction, target, config::TrainingConfig)
    primary = BLRLosses.BLRModel.primary_tf_output(prediction)
    return config.lag_marginal_nmse_weight *
               blr_lag_marginal_nmse_loss(primary, target; nT_neg=config.nT_neg) +
           config.lag_marginal_w1_weight *
               blr_lag_marginal_w1_loss(primary, target; dt_out=1)
end

function _scheduled_training_loss(tf_prediction, driver_prediction, y_tf, y_drv,
                                  config::TrainingConfig, epoch::Int,
                                  phase::Symbol)
    if phase == :lag_pretrain
        alpha = max(config.alpha_drv_min,
                    config.alpha_drv_init * config.alpha_drv_decay^(epoch - 1))
        return _lag_objective(tf_prediction, y_tf, config) +
               alpha * driver_loss_equal_samples(driver_prediction, y_drv)
    end
    return blr_loss_dual_outputs_scheduled(
        tf_prediction, driver_prediction, y_tf, y_drv, epoch - 1;
        _loss_options(config)...)
end

function _tf_quality_metrics(prediction, target, config::TrainingConfig)
    primary = BLRLosses.BLRModel.primary_tf_output(prediction)
    lag_nmse = blr_lag_marginal_nmse_loss(primary, target; nT_neg=config.nT_neg)
    lag_w1 = blr_lag_marginal_w1_loss(primary, target; dt_out=1)
    return (
        w1=blr_w1_massweighted(primary, target; dt_out=1),
        image_nmse=blr_image_nmse_loss(primary, target; nT_neg=config.nT_neg),
        lag_nmse,
        lag_w1,
        lag_score=config.lag_marginal_nmse_weight * lag_nmse +
                  config.lag_marginal_w1_weight * lag_w1,
    )
end

"""Post-epoch validation metrics from one forward pass per resident batch."""
function _validation_metrics(model, split::ResidentBLRSplit,
                             config::TrainingConfig, epoch::Int, phase::Symbol)
    to_device = _device(config.use_gpu)
    Flux.testmode!(model)
    loss_sum = 0.0
    w1_sum = 0.0
    image_nmse_sum = 0.0
    lag_nmse_sum = 0.0
    lag_w1_sum = 0.0
    lag_score_sum = 0.0
    sample_count = 0
    for (x, y_tf, y_drv) in each_blr_batch(split; batch_size=config.batch_size)
        x_device = to_device(x)
        y_tf_device = to_device(y_tf)
        y_drv_device = to_device(y_drv)
        tf_prediction, driver_prediction = model(x_device)
        loss = _scheduled_training_loss(
            tf_prediction, driver_prediction, y_tf_device, y_drv_device,
            config, epoch, phase)
        quality = _tf_quality_metrics(tf_prediction, y_tf_device, config)
        n = size(x, 3)
        loss_sum += Float64(Flux.cpu(loss)) * n
        w1_sum += Float64(Flux.cpu(quality.w1)) * n
        image_nmse_sum += Float64(Flux.cpu(quality.image_nmse)) * n
        lag_nmse_sum += Float64(Flux.cpu(quality.lag_nmse)) * n
        lag_w1_sum += Float64(Flux.cpu(quality.lag_w1)) * n
        lag_score_sum += Float64(Flux.cpu(quality.lag_score)) * n
        sample_count += n
    end
    sample_count > 0 || error("Cannot evaluate an empty validation split")
    return (loss=loss_sum / sample_count, w1=w1_sum / sample_count,
            image_nmse=image_nmse_sum / sample_count,
            lag_nmse=lag_nmse_sum / sample_count,
            lag_w1=lag_w1_sum / sample_count,
            lag_score=lag_score_sum / sample_count)
end

const _RESUME_CONFIG_EXEMPT = Set((:save_dir, :n_ensemble, :member_start,
                                   :max_epochs, :use_gpu, :skip_check))

function _check_resume_config(saved, current::TrainingConfig)
    for name in fieldnames(TrainingConfig)
        name in _RESUME_CONFIG_EXEMPT && continue
        hasproperty(saved, name) || error("Resume checkpoint lacks training field $name")
        getproperty(saved, name) == getfield(current, name) ||
            error("Resume checkpoint $name=$(getproperty(saved, name)) does not match " *
                  "requested $(getfield(current, name))")
    end
end

function _save_resume_checkpoint(path, model, optimizer_state, config, model_config;
                                 completed_epoch, train_history, validation_loss_history,
                                 train_w1_history, validation_history,
                                 validation_image_nmse_history,
                                 validation_lag_nmse_history,
                                 validation_lag_w1_history, phase_history,
                                 best_metric, best_epoch, stale_epochs,
                                 best_lag_score, best_lag_epoch,
                                 lag_reference_score)
    partial = path * ".partial"
    rm(partial; force=true)
    model_config_record = NamedTuple{fieldnames(BLRModelConfig)}(
        Tuple(getfield(model_config, name) for name in fieldnames(BLRModelConfig)))
    jldsave(partial;
        schema_version="blr_training_resume_v2",
        model_state=Flux.state(Flux.cpu(model)),
        optimizer_state=Flux.state(Flux.cpu(optimizer_state)),
        training_config=_config_namedtuple(config),
        model_config=model_config_record,
        completed_epoch, train_history, validation_loss_history,
        train_w1_history, validation_history, validation_image_nmse_history,
        validation_lag_nmse_history, validation_lag_w1_history, phase_history,
        best_metric, best_epoch, stale_epochs, best_lag_score, best_lag_epoch,
        lag_reference_score)
    mv(partial, path; force=true)
    return path
end

function _restore_resume_checkpoint!(path, model, optimizer_state,
                                     config::TrainingConfig, model_config)
    saved = JLD2.load(path)
    get(saved, "schema_version", "") == "blr_training_resume_v2" ||
        error("Unknown BLR resume-checkpoint schema in $path")
    _check_resume_config(saved["training_config"], config)
    saved_model_config = saved["model_config"]
    hasproperty(saved_model_config, :head_type) ||
        error("Resume checkpoint $path has no head_type; legacy head checkpoints are unsupported")
    for name in fieldnames(BLRModelConfig)
        getproperty(saved_model_config, name) == getfield(model_config, name) ||
            error("Resume model configuration changed at $name")
    end
    Flux.loadmodel!(model, saved["model_state"])
    Flux.loadmodel!(optimizer_state, saved["optimizer_state"])
    train_history = Float64.(saved["train_history"])
    n_saved_epochs = length(train_history)
    return (
        completed_epoch=Int(saved["completed_epoch"]),
        train_history=train_history,
        validation_loss_history=haskey(saved, "validation_loss_history") ?
            Float64.(saved["validation_loss_history"]) : fill(NaN, n_saved_epochs),
        train_w1_history=haskey(saved, "train_w1_history") ?
            Float64.(saved["train_w1_history"]) : fill(NaN, n_saved_epochs),
        validation_history=Float64.(saved["validation_history"]),
        validation_image_nmse_history=Float64.(saved["validation_image_nmse_history"]),
        validation_lag_nmse_history=Float64.(saved["validation_lag_nmse_history"]),
        validation_lag_w1_history=Float64.(saved["validation_lag_w1_history"]),
        phase_history=Symbol.(saved["phase_history"]),
        best_metric=Float64(saved["best_metric"]),
        best_epoch=Int(saved["best_epoch"]),
        stale_epochs=Int(saved["stale_epochs"]),
        best_lag_score=Float64(saved["best_lag_score"]),
        best_lag_epoch=Int(saved["best_lag_epoch"]),
        lag_reference_score=Float64(saved["lag_reference_score"]),
    )
end

function _seed_training_epoch!(config::TrainingConfig, member::Int, epoch::Int)
    epoch_seed = config.seed + 1_000_003 * member + 10_007 * epoch
    Random.seed!(epoch_seed)
    config.use_gpu && CUDA.seed!(epoch_seed)
end

function _duration_string(seconds::Real)
    total = max(0, round(Int, seconds))
    hours, remainder = divrem(total, 3600)
    minutes, seconds_remaining = divrem(remainder, 60)
    return @sprintf("%02d:%02d:%02d", hours, minutes, seconds_remaining)
end

function _progress_bar(epoch::Int, max_epochs::Int; width::Int=25)
    fraction = clamp(epoch / max_epochs, 0, 1)
    if epoch >= max_epochs
        return "[" * "="^width * "]"
    end
    completed = clamp(floor(Int, fraction * width), 0, width - 1)
    return "[" * "="^completed * ">" * " "^(width - completed - 1) * "]"
end

function _render_epoch_progress(member, epoch, max_epochs,
                                train_history, validation_loss_history,
                                train_w1_history, validation_history,
                                validation_image_nmse_history,
                                validation_lag_nmse_history,
                                validation_lag_w1_history, phase,
                                training_started, session_start_epoch)
    session_epochs = max(epoch - session_start_epoch, 1)
    elapsed = max(time() - training_started, eps(Float64))
    rate = session_epochs / elapsed
    eta = (max_epochs - epoch) / max(rate, eps(Float64))
    percent = round(Int, 100 * epoch / max_epochs)
    summary = @sprintf(
        "member %03d %s %3d%% epoch %03d/%03d — %s — ETA %s (%.3g it/s)\n  loss train/validation = %.6f / %.6f | channel W1 [days] train/validation = %.6f / %.6f\n  validation lag NMSE/W1 = %.6f / %.6f days | image NMSE = %.6f",
        member, _progress_bar(epoch, max_epochs), percent, epoch, max_epochs,
        _phase_label(phase), _duration_string(eta), rate, last(train_history),
        last(validation_loss_history), last(train_w1_history),
        last(validation_history), last(validation_lag_nmse_history),
        last(validation_lag_w1_history), last(validation_image_nmse_history))
    epochs = collect(1:length(train_history))
    try
        loss_plot = lineplot(
            epochs, [train_history validation_loss_history];
            name=["train" "validation"], color=[:blue :red], xlabel="epoch",
            ylabel="scheduled loss", title="Scheduled loss", compact=true)
        w1_plot = lineplot(
            epochs, [train_w1_history validation_history];
            name=["train" "validation"], color=[:blue :red], xlabel="epoch",
            ylabel="W1 [days]", title="Mass-weighted W1", compact=true)
        plot_text = sprint(print, gridplot([loss_plot, w1_plot]); context=:color => true)
        return summary * "\n" * plot_text * "\n"
    catch err
        return summary * "\n  progress plot unavailable: " * sprint(showerror, err) * "\n"
    end
end

"""Replace only the prior live frame, leaving all startup output above it intact."""
function _replace_progress_frame(frame::AbstractString, previous_lines::Int; io=stdout)
    previous_lines >= 0 || error("previous_lines must be nonnegative")
    for _ in 1:previous_lines
        print(io, "\033[1A\033[2K")
    end
    normalized = endswith(frame, '\n') ? String(frame) : String(frame) * "\n"
    print(io, normalized)
    flush(io)
    return count(==('\n'), normalized)
end

function _train_member(config::TrainingConfig, member::Int, shapes, split_bookkeeping,
                       resident::ResidentBLRData)
    member_dir = joinpath(config.save_dir, "member_$(lpad(member, 3, '0'))")
    mkpath(member_dir)
    lag_checkpoint_path = joinpath(member_dir, "model_lag_pretrain_checkpoint.jld2")
    checkpoint_path = joinpath(member_dir, "model_autostop_checkpoint.jld2")
    resume_path = joinpath(member_dir, "training_resume_checkpoint.jld2")
    final_path = joinpath(member_dir, "model_final.jld2")
    config_path = joinpath(member_dir, "training_config.jld2")

    if isfile(final_path)
        println("Member $(lpad(member, 3, '0')) already complete: $final_path")
        flush(stdout)
        return (member_dir=member_dir, checkpoint_path=checkpoint_path,
                resume_path=resume_path, final_path=final_path, config_path=config_path,
                best_metric=NaN, best_epoch=0, skipped=true)
    end

    Random.seed!(member * 7919)
    model_config = BLRModelConfig(
        nT=shapes.nT, nInputChannels=shapes.n_input,
        nT_out=shapes.nT_out, nVelocity=shapes.n_velocity,
        maxChannels=config.max_channels, velocityRank=config.velocity_rank,
        head_type=config.head_type, head_features=config.head_features,
        head_blocks=config.head_blocks,
        dropout_rate=config.dropout_rate)
    to_device = _device(config.use_gpu)
    model_cpu = build_blr_model(model_config)
    optimizer = config.weight_decay > 0 ?
        Flux.AdamW(config.learning_rate, (0.9f0, 0.999f0), config.weight_decay) :
        Flux.Adam(config.learning_rate)
    optimizer_state_cpu = Flux.setup(optimizer, model_cpu)

    train_history = Float64[]
    validation_loss_history = Float64[]
    train_w1_history = Float64[]
    validation_history = Float64[]
    validation_image_nmse_history = Float64[]
    validation_lag_nmse_history = Float64[]
    validation_lag_w1_history = Float64[]
    phase_history = Symbol[]
    best_metric = Inf
    best_epoch = 0
    best_lag_score = Inf
    best_lag_epoch = 0
    lag_reference_score = Inf
    stale_epochs = 0
    completed_epoch = 0
    if isfile(resume_path)
        restored = _restore_resume_checkpoint!(resume_path, model_cpu, optimizer_state_cpu,
                                               config, model_config)
        completed_epoch = restored.completed_epoch
        train_history = restored.train_history
        validation_loss_history = restored.validation_loss_history
        train_w1_history = restored.train_w1_history
        validation_history = restored.validation_history
        validation_image_nmse_history = restored.validation_image_nmse_history
        validation_lag_nmse_history = restored.validation_lag_nmse_history
        validation_lag_w1_history = restored.validation_lag_w1_history
        phase_history = restored.phase_history
        best_metric = restored.best_metric
        best_epoch = restored.best_epoch
        stale_epochs = restored.stale_epochs
        best_lag_score = restored.best_lag_score
        best_lag_epoch = restored.best_lag_epoch
        lag_reference_score = restored.lag_reference_score
        println("Resuming member $(lpad(member, 3, '0')) after epoch $completed_epoch " *
                "(best 2D epoch $best_epoch, selection metric=$best_metric; " *
                "best lag epoch $best_lag_epoch)")
    elseif isfile(checkpoint_path)
        println("Ignoring legacy best-model checkpoint without optimizer/epoch state: " *
                "$checkpoint_path")
        println("Starting member $(lpad(member, 3, '0')) from scratch")
    end
    flush(stdout)
    model = to_device(model_cpu)
    optimizer_state = to_device(optimizer_state_cpu)
    training_started = time()
    session_start_epoch = completed_epoch
    progress_frame_lines = 0
    println("Member $(lpad(member, 3, '0')) epoch progress begins below; " *
            "startup diagnostics above this line remain fixed")
    flush(stdout)

    for epoch in completed_epoch + 1:config.max_epochs
        phase = _training_phase(config, epoch)
        if phase == :joint && stale_epochs >= config.autostop_patience
            println("Autostop was already satisfied at epoch $completed_epoch; " *
                    "finalizing member $(lpad(member, 3, '0'))")
            flush(stdout)
            break
        end
        _seed_training_epoch!(config, member, epoch)
        _set_training_phase!(optimizer_state, config, phase)
        _set_phase_model_mode!(model, config, phase)
        loss_sum = 0.0
        train_w1_sum = 0.0
        sample_count = 0
        for (batch_number, (x, y_tf, y_drv)) in enumerate(each_blr_batch(
                resident.train; batch_size=config.batch_size,
                shuffle=true, seed=config.seed + 1000 * member + epoch))
            x_device = to_device(x)
            y_tf_device = to_device(y_tf)
            y_drv_device = to_device(y_drv)
            augmented = blr_augment_input(x_device;
                noise_frac=config.aug_noise_frac,
                epoch_dropout=config.aug_epoch_dropout,
                vel_dropout=config.aug_vel_dropout,
                rng=MersenneTwister(config.seed + epoch * 10_000 + batch_number))
            (loss, train_w1), gradients = Flux.withgradient(model) do current_model
                tf_prediction, driver_prediction = current_model(augmented)
                scheduled_loss = _scheduled_training_loss(
                    tf_prediction, driver_prediction, y_tf_device, y_drv_device,
                    config, epoch, phase)
                prediction = BLRLosses.BLRModel.primary_tf_output(tf_prediction)
                w1 = blr_w1_massweighted(prediction, y_tf_device; dt_out=1)
                return (scheduled_loss, w1)
            end
            Flux.update!(optimizer_state, model, gradients[1])
            n = size(x, 3)
            loss_sum += Float64(Flux.cpu(loss)) * n
            train_w1_sum += Float64(Flux.cpu(train_w1)) * n
            sample_count += n
        end
        train_loss = loss_sum / sample_count
        train_w1 = train_w1_sum / sample_count
        validation = _validation_metrics(
            model, resident.validation, config, epoch, phase)
        validation_loss = validation.loss
        push!(train_history, train_loss)
        push!(validation_loss_history, validation_loss)
        push!(train_w1_history, train_w1)
        push!(validation_history, validation.w1)
        push!(validation_image_nmse_history, validation.image_nmse)
        push!(validation_lag_nmse_history, validation.lag_nmse)
        push!(validation_lag_w1_history, validation.lag_w1)
        push!(phase_history, phase)

        if phase == :lag_pretrain
            if validation.lag_score < best_lag_score
                best_lag_score = validation.lag_score
                best_lag_epoch = epoch
                save_blr_model(model, lag_checkpoint_path, model_config)
            end
            stale_epochs = 0
        else
            guard_limit = lag_reference_score * (1 + config.lag_guard_tolerance)
            lag_guard_pass = !isfinite(lag_reference_score) ||
                             validation.lag_score <= guard_limit + eps(Float64)
            selection_metric = validation.image_nmse
            if lag_guard_pass &&
                    selection_metric < best_metric - config.autostop_min_delta
                best_metric = selection_metric
                best_epoch = epoch
                stale_epochs = 0
                save_blr_model(model, checkpoint_path, model_config)
            elseif phase == :joint
                stale_epochs += 1
            end
        end

        if phase == :lag_pretrain && epoch == config.lag_pretrain_epochs
            isfile(lag_checkpoint_path) ||
                error("No finite lag-pretraining checkpoint was created for member $member")
            best_lag_model, _ = load_blr_model(lag_checkpoint_path)
            Flux.loadmodel!(model, Flux.state(to_device(best_lag_model)))
            optimizer_state = Flux.setup(optimizer, model)
            lag_reference_score = best_lag_score
            stale_epochs = 0
            @printf("\nMember %03d restored protected 1D checkpoint from epoch %d (validation lag score %.6f) before velocity warm-up\n",
                    member, best_lag_epoch, lag_reference_score)
            flush(stdout)
        end
        _save_resume_checkpoint(resume_path, model, optimizer_state, config, model_config;
            completed_epoch=epoch, train_history=train_history,
            validation_loss_history=validation_loss_history,
            train_w1_history=train_w1_history,
            validation_history=validation_history,
            validation_image_nmse_history=validation_image_nmse_history,
            validation_lag_nmse_history=validation_lag_nmse_history,
            validation_lag_w1_history=validation_lag_w1_history,
            phase_history=phase_history, best_metric=best_metric,
            best_epoch=best_epoch, stale_epochs=stale_epochs,
            best_lag_score=best_lag_score, best_lag_epoch=best_lag_epoch,
            lag_reference_score=lag_reference_score)
        frame = _render_epoch_progress(
            member, epoch, config.max_epochs, train_history,
            validation_loss_history, train_w1_history, validation_history,
            validation_image_nmse_history, validation_lag_nmse_history,
            validation_lag_w1_history, phase,
            training_started, session_start_epoch)
        progress_frame_lines = _replace_progress_frame(frame, progress_frame_lines)
        phase == :joint && stale_epochs >= config.autostop_patience && break
    end

    isfile(checkpoint_path) || error("No finite validation checkpoint was created for member $member")
    best_model, _ = load_blr_model(checkpoint_path)
    save_blr_model(best_model, final_path, model_config)
    model_config_record = NamedTuple{fieldnames(BLRModelConfig)}(
        Tuple(getfield(model_config, name) for name in fieldnames(BLRModelConfig)))
    jldsave(config_path;
        training_config=_config_namedtuple(config), model_config=model_config_record,
        train_history, validation_loss_history, train_w1_history,
        validation_history, validation_image_nmse_history,
        validation_lag_nmse_history, validation_lag_w1_history, phase_history,
        best_metric, best_epoch, best_lag_score, best_lag_epoch,
        lag_reference_score,
        train_indices=split_bookkeeping.train,
        validation_indices=split_bookkeeping.validation,
        test_indices=split_bookkeeping.test)
    return (member_dir=member_dir, checkpoint_path=checkpoint_path,
            resume_path=resume_path, final_path=final_path, config_path=config_path,
            best_metric=best_metric, best_epoch=best_epoch, skipped=false)
end

function train_blr(config::TrainingConfig)
    config.head_type == "conditional2d" ||
        error("unsupported BLR head_type \"$(config.head_type)\"; expected \"conditional2d\"")
    isfile(config.data) || error("Tensor cache does not exist: $(config.data)")
    mkpath(config.save_dir)
    resident = load_resident_blr_data(config.data)
    shapes, train_ids, validation_ids, test_ids = _startup_check(config, resident)
    bookkeeping = (train=train_ids, validation=validation_ids, test=test_ids)
    results = []
    for member in config.member_start:config.member_start + config.n_ensemble - 1
        push!(results, _train_member(config, member, shapes, bookkeeping, resident))
        GC.gc(true)
        config.use_gpu && CUDA.reclaim()
    end
    return results
end

function _argument_dict(args)
    values = Dict{String,String}()
    flags = Set{String}()
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("Unexpected argument $(args[i])")
        if args[i] in ("--gpu", "--skip_check")
            push!(flags, args[i]); i += 1
        else
            i == length(args) && error("Missing value for $(args[i])")
            values[args[i]] = args[i + 1]; i += 2
        end
    end
    return values, flags
end

function parse_training_args(args=ARGS)
    values, flags = _argument_dict(args)
    haskey(values, "--data") || error("Usage: train_blr.jl --data CACHE.h5 [options]")
    getv(name, default, type) = parse(type, get(values, name, string(default)))
    return TrainingConfig(
        data=values["--data"],
        save_dir=get(values, "--save_dir", joinpath(@__DIR__, "../../models/blr/default_run")),
        n_ensemble=getv("--n_ensemble", 1, Int),
        member_start=getv("--member_start", 1, Int),
        max_epochs=getv("--max_epochs", 150, Int),
        batch_size=getv("--batch_size", 8, Int),
        max_channels=getv("--max_channels", 16, Int),
        velocity_rank=getv("--velocity_rank", 12, Int),
        head_type=get(values, "--head_type", "conditional2d"),
        head_features=getv("--head_features", 8, Int),
        head_blocks=getv("--head_blocks", 2, Int),
        dropout_rate=getv("--dropout_rate", 0.1, Float32),
        learning_rate=getv("--lr", 3e-4, Float32),
        weight_decay=getv("--weight_decay", 0, Float32),
        seed=getv("--seed", 42, Int),
        use_gpu="--gpu" in flags,
        nT_neg=getv("--nT_neg", 8, Int),
        w1_weight=getv("--w1_weight", 0.2, Float32),
        logtail_weight=getv("--logtail_weight", 0.1, Float32),
        neg_penalty_weight=getv("--neg_penalty_weight", 1, Float32),
        lambda_tv_t=getv("--lambda_tv_t", 0.05, Float32),
        lambda_curv_t=getv("--lambda_curv_t", 0.005, Float32),
        lambda_tv_v=getv("--lambda_tv_v", 0.05, Float32),
        lambda_curv_v=getv("--lambda_curv_v", 0.005, Float32),
        moment_scale=getv("--moment_scale", 1, Float32),
        contrast_weight=getv("--contrast_weight", 0, Float32),
        variance_floor_weight=getv("--variance_floor_weight", 0, Float32),
        variance_floor_ratio=getv("--variance_floor_ratio", 0.3, Float32),
        covariance_floor_weight=getv("--covariance_floor_weight", 0, Float32),
        covariance_floor_ratio=getv("--covariance_floor_ratio", 0.5, Float32),
        image_l1_weight=getv("--image_l1_weight", 0, Float32),
        image_nmse_weight=getv("--image_nmse_weight", 0, Float32),
        lag_marginal_nmse_weight=getv("--lag_marginal_nmse_weight", 0, Float32),
        lag_marginal_w1_weight=getv("--lag_marginal_w1_weight", 0, Float32),
        gradient_match_weight=getv("--gradient_match_weight", 0, Float32),
        curvature_match_weight=getv("--curvature_match_weight", 0, Float32),
        lag_pretrain_epochs=getv("--lag_pretrain_epochs", 0, Int),
        velocity_warmup_epochs=getv("--velocity_warmup_epochs", 0, Int),
        lag_guard_tolerance=getv("--lag_guard_tolerance", 0, Float32),
        alpha_drv_init=getv("--alpha_drv_init", 1, Float32),
        alpha_drv_min=getv("--alpha_drv_min", 0.1, Float32),
        alpha_drv_decay=getv("--alpha_drv_decay", 0.95, Float32),
        aug_noise_frac=getv("--aug_noise_frac", 0, Float32),
        aug_epoch_dropout=getv("--aug_epoch_dropout", 0, Float32),
        aug_vel_dropout=getv("--aug_vel_dropout", 0, Float32),
        autostop_min_delta=getv("--autostop_min_delta", 0.01, Float64),
        autostop_patience=getv("--autostop_patience", 15, Int),
        skip_check="--skip_check" in flags,
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .BLRTraining
    results = train_blr(parse_training_args())
    println("BLR training complete: ", join(getproperty.(results, :member_dir), ", "))
end
