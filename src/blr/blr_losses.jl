module BLRLosses

using Flux
using Statistics

include(joinpath(@__DIR__, "blr_model.jl"))
using .BLRModel

export blr_channel_weights, blr_w1_massweighted, velocity_tv,
       velocity_curvature, driver_loss_equal_samples,
       blr_image_l1_loss, blr_gradient_match_loss, blr_curvature_match_loss,
       blr_image_nmse_loss, blr_lag_marginal_nmse_loss,
       blr_lag_marginal_w1_loss,
       blr_fine_structure_metrics,
       blr_tf_prediction_loss, blr_loss_dual_outputs_scheduled,
       blr_loss_dual_head_scheduled,
       blr_loss_components, blr_batch_contrast_loss,
       blr_batch_variance_ratio, blr_variance_floor_loss,
       blr_batch_covariance_ratio, blr_covariance_floor_loss

"""
Per-sample velocity-channel weights derived only from the true map.

The reference is the mean channel mass, never a particular velocity wing. Empty wings
therefore receive a finite capped weight while physical inter-channel amplitudes remain in
the target itself.
"""
function blr_channel_weights(y; clamp_frac::Real=0.3, eps::Real=1f-6)
    mass = sum(max.(y, zero(eltype(y))); dims=1)
    reference = sum(mass; dims=2) ./ size(y, 2)
    denominator = max.(mass, eltype(y)(clamp_frac) .* reference, eltype(y)(eps))
    return (reference ./ denominator) .^ 2
end

"""True-mass-weighted mean one-dimensional Wasserstein distance in lag units."""
function blr_w1_massweighted(prediction, target; dt_out::Real=1, eps::Real=1f-6)
    pred = max.(prediction, zero(eltype(prediction)))
    truth = max.(target, zero(eltype(target)))
    pred_mass = sum(pred; dims=1)
    true_mass = sum(truth; dims=1)
    pred_cdf = cumsum(pred ./ (pred_mass .+ eltype(pred)(eps)); dims=1)
    true_cdf = cumsum(truth ./ (true_mass .+ eltype(truth)(eps)); dims=1)
    per_channel = eltype(pred)(dt_out) .* sum(abs.(pred_cdf .- true_cdf); dims=1)
    sample_mass = sum(true_mass; dims=2)
    channel_weight = true_mass ./ (sample_mass .+ eltype(truth)(eps))
    return mean(sum(channel_weight .* per_channel; dims=2))
end

velocity_tv(y) = mean(abs.(y[:, 2:end, :] .- y[:, 1:end-1, :]))

function velocity_curvature(y)
    second = y[:, 3:end, :] .- 2 .* y[:, 2:end-1, :] .+ y[:, 1:end-2, :]
    return mean(second .^ 2)
end

function _normalized_signed_maps(prediction, target, nT_neg::Integer;
                                 eps::Real=1f-6)
    0 <= nT_neg < size(target, 1) ||
        error("nT_neg must satisfy 0 <= nT_neg < number of lag bins")
    # Negative lags are now legitimate targets for a controlled subset of the
    # parametric family, so image/detail comparisons must use the entire signed grid.
    lag_range = axes(target, 1)
    pred = prediction[lag_range, :, :]
    truth = target[lag_range, :, :]
    pred_mass = sum(abs.(pred); dims=(1, 2))
    true_mass = sum(abs.(truth); dims=(1, 2))
    epsilon = eltype(prediction)(eps)
    return pred ./ (pred_mass .+ epsilon), truth ./ (true_mass .+ epsilon)
end

"""Per-sample L1 distance between unit-mass signed-lag transfer-function maps."""
function blr_image_l1_loss(prediction, target; nT_neg::Integer=8, eps::Real=1f-6)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    return mean(sum(abs.(pred .- truth); dims=(1, 2)))
end

function _normalized_mse(pred, truth; eps::Real=1f-12)
    numerator = sum((pred .- truth) .^ 2; dims=(1, 2))
    denominator = sum(truth .^ 2; dims=(1, 2))
    return mean(numerator ./ (denominator .+ eltype(pred)(eps)))
end

"""Unit-mass, per-sample 2D image NMSE over all signed-delay pixels."""
function blr_image_nmse_loss(prediction, target;
                             nT_neg::Integer=8, eps::Real=1f-12)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    return _normalized_mse(pred, truth; eps=eps)
end

"""Unit-mass NMSE of the velocity-collapsed signed-delay transfer function."""
function blr_lag_marginal_nmse_loss(prediction, target;
                                    nT_neg::Integer=8, eps::Real=1f-12)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    return _normalized_mse(sum(pred; dims=2), sum(truth; dims=2); eps=eps)
end

"""One-dimensional W1 of the velocity-collapsed transfer function."""
function blr_lag_marginal_w1_loss(prediction, target; dt_out::Real=1)
    pred_lag = sum(BLRModel.primary_tf_output(prediction); dims=2)
    true_lag = sum(target; dims=2)
    return BLRModel.tf_w1_mean(pred_lag, true_lag; dt_out=Float32(dt_out))
end

function _symmetric_detail_mismatch_per_sample(pred_detail, true_detail;
                                               eps::Real=1f-6)
    numerator = sum(abs.(pred_detail .- true_detail); dims=(1, 2))
    denominator = sum(abs.(pred_detail); dims=(1, 2)) .+
                  sum(abs.(true_detail); dims=(1, 2))
    return vec(numerator ./ (denominator .+ eltype(pred_detail)(eps)))
end

_symmetric_detail_mismatch(pred_detail, true_detail; eps::Real=1f-6) =
    mean(_symmetric_detail_mismatch_per_sample(pred_detail, true_detail; eps=eps))

"""
Match signed first differences along both physical image axes.

The maps are normalized per sample first. A symmetric normalization keeps each axis
bounded and well behaved even for nearly featureless targets.
"""
function blr_gradient_match_loss(prediction, target;
                                 nT_neg::Integer=8, eps::Real=1f-6)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    lag = _symmetric_detail_mismatch(
        pred[2:end, :, :] .- pred[1:end-1, :, :],
        truth[2:end, :, :] .- truth[1:end-1, :, :]; eps=eps)
    velocity = _symmetric_detail_mismatch(
        pred[:, 2:end, :] .- pred[:, 1:end-1, :],
        truth[:, 2:end, :] .- truth[:, 1:end-1, :]; eps=eps)
    return (lag + velocity) / 2
end

"""Match signed second differences along lag and velocity on unit-mass maps."""
function blr_curvature_match_loss(prediction, target;
                                  nT_neg::Integer=8, eps::Real=1f-6)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    size(pred, 1) >= 3 || error("At least three physical lag bins are required")
    size(pred, 2) >= 3 || error("At least three velocity bins are required")
    lag = _symmetric_detail_mismatch(
        pred[3:end, :, :] .- 2 .* pred[2:end-1, :, :] .+ pred[1:end-2, :, :],
        truth[3:end, :, :] .- 2 .* truth[2:end-1, :, :] .+ truth[1:end-2, :, :];
        eps=eps)
    velocity = _symmetric_detail_mismatch(
        pred[:, 3:end, :] .- 2 .* pred[:, 2:end-1, :] .+ pred[:, 1:end-2, :],
        truth[:, 3:end, :] .- 2 .* truth[:, 2:end-1, :] .+ truth[:, 1:end-2, :];
        eps=eps)
    return (lag + velocity) / 2
end

"""
Per-sample shape and detail metrics for validation diagnostics.

All comparisons use unit-mass signed-lag maps. Map and marginal L1 values use the
conventional one-half factor and therefore lie between zero and one; interaction L1 uses
the same scaling but compares signed residual maps. Detail-retention ratios report
predicted over target total variation or absolute curvature separately on the two image
axes; a value near one indicates matched aggregate detail, but the symmetric mismatch
fields are needed to test whether that detail is in the correct locations.
"""
function blr_fine_structure_metrics(prediction, target;
                                    nT_neg::Integer=8, eps::Real=1f-6)
    pred, truth = _normalized_signed_maps(prediction, target, nT_neg; eps=eps)
    size(pred, 1) >= 3 || error("At least three physical lag bins are required")
    size(pred, 2) >= 3 || error("At least three velocity bins are required")
    epsilon = eltype(prediction)(eps)

    pred_lag = sum(pred; dims=2)
    true_lag = sum(truth; dims=2)
    pred_velocity = sum(pred; dims=1)
    true_velocity = sum(truth; dims=1)
    pred_independent = pred_lag .* pred_velocity
    true_independent = true_lag .* true_velocity

    pred_lag_gradient = pred[2:end, :, :] .- pred[1:end-1, :, :]
    true_lag_gradient = truth[2:end, :, :] .- truth[1:end-1, :, :]
    pred_velocity_gradient = pred[:, 2:end, :] .- pred[:, 1:end-1, :]
    true_velocity_gradient = truth[:, 2:end, :] .- truth[:, 1:end-1, :]
    pred_lag_curvature = pred[3:end, :, :] .- 2 .* pred[2:end-1, :, :] .+
                         pred[1:end-2, :, :]
    true_lag_curvature = truth[3:end, :, :] .- 2 .* truth[2:end-1, :, :] .+
                         truth[1:end-2, :, :]
    pred_velocity_curvature = pred[:, 3:end, :] .- 2 .* pred[:, 2:end-1, :] .+
                              pred[:, 1:end-2, :]
    true_velocity_curvature = truth[:, 3:end, :] .- 2 .* truth[:, 2:end-1, :] .+
                              truth[:, 1:end-2, :]

    l1_per_sample(a, b) = vec(0.5f0 .* sum(abs.(a .- b); dims=(1, 2)))
    detail_ratio(a, b) = vec(sum(abs.(a); dims=(1, 2)) ./
                             (sum(abs.(b); dims=(1, 2)) .+ epsilon))
    lag_gradient_mismatch = _symmetric_detail_mismatch_per_sample(
        pred_lag_gradient, true_lag_gradient; eps=eps)
    velocity_gradient_mismatch = _symmetric_detail_mismatch_per_sample(
        pred_velocity_gradient, true_velocity_gradient; eps=eps)
    lag_curvature_mismatch = _symmetric_detail_mismatch_per_sample(
        pred_lag_curvature, true_lag_curvature; eps=eps)
    velocity_curvature_mismatch = _symmetric_detail_mismatch_per_sample(
        pred_velocity_curvature, true_velocity_curvature; eps=eps)

    return (
        map_l1=l1_per_sample(pred, truth),
        lag_marginal_l1=l1_per_sample(pred_lag, true_lag),
        velocity_marginal_l1=l1_per_sample(pred_velocity, true_velocity),
        interaction_l1=l1_per_sample(pred .- pred_independent,
                                     truth .- true_independent),
        lag_tv_ratio=detail_ratio(pred_lag_gradient, true_lag_gradient),
        velocity_tv_ratio=detail_ratio(pred_velocity_gradient,
                                       true_velocity_gradient),
        lag_curvature_ratio=detail_ratio(pred_lag_curvature, true_lag_curvature),
        velocity_curvature_ratio=detail_ratio(pred_velocity_curvature,
                                              true_velocity_curvature),
        gradient_mismatch=(lag_gradient_mismatch .+
                           velocity_gradient_mismatch) ./ 2,
        curvature_mismatch=(lag_curvature_mismatch .+
                            velocity_curvature_mismatch) ./ 2,
    )
end

"""
Masked driver MSE normalized within each sample and then averaged across samples.

This prevents long-baseline campaigns from receiving more auxiliary-loss weight merely
because they contain more valid grid cells.
"""
function driver_loss_equal_samples(prediction, target_and_mask; eps::Real=1f-6)
    size(prediction, 2) == 1 || error("Driver prediction must have one channel")
    size(target_and_mask, 2) == 2 || error("Driver target must contain value and validity")
    target = target_and_mask[:, 1:1, :]
    validity = target_and_mask[:, 2:2, :]
    squared = (prediction .- target) .^ 2 .* validity
    per_sample = sum(squared; dims=(1, 2)) ./
                 (sum(validity; dims=(1, 2)) .+ eltype(prediction)(eps))
    return mean(per_sample)
end

"""Normalized correspondence loss for sample deviations from the batch mean."""
function blr_batch_contrast_loss(prediction, target; eps::Real=1f-6)
    size(target, 3) > 1 || return zero(eltype(prediction))
    prediction_centered = prediction .- mean(prediction; dims=3)
    target_centered = target .- mean(target; dims=3)
    target_variance = mean(target_centered .^ 2)
    return mean((prediction_centered .- target_centered) .^ 2) /
           (target_variance + eltype(prediction)(eps))
end

"""Population variance ratio within a training batch."""
function blr_batch_variance_ratio(prediction, target; eps::Real=1f-6)
    size(target, 3) > 1 || return zero(eltype(prediction))
    prediction_centered = prediction .- mean(prediction; dims=3)
    target_centered = target .- mean(target; dims=3)
    return mean(prediction_centered .^ 2) /
           (mean(target_centered .^ 2) + eltype(prediction)(eps))
end

"""Target-normalized covariance of batch-centered prediction and target deviations."""
function blr_batch_covariance_ratio(prediction, target; eps::Real=1f-6)
    size(target, 3) > 1 || return zero(eltype(prediction))
    prediction_centered = prediction .- mean(prediction; dims=3)
    target_centered = target .- mean(target; dims=3)
    return mean(prediction_centered .* target_centered) /
           (mean(target_centered .^ 2) + eltype(prediction)(eps))
end

"""
Linear floor on aligned sample-specific amplitude.

Unlike a variance-only floor, uncorrelated or anticorrelated prediction variance does not
satisfy this constraint because the measured quantity is prediction-target covariance.
"""
function blr_covariance_floor_loss(prediction, target;
                                   floor_ratio::Real=0.5, eps::Real=1f-6)
    size(target, 3) > 1 || return zero(eltype(prediction))
    target_centered = target .- mean(target; dims=3)
    target_variance = mean(target_centered .^ 2)
    ratio = blr_batch_covariance_ratio(prediction, target; eps=eps)
    active = ifelse(target_variance > eltype(prediction)(eps),
                    one(eltype(prediction)), zero(eltype(prediction)))
    shortfall = max(zero(eltype(prediction)), eltype(prediction)(floor_ratio) - ratio)
    return active * shortfall
end


"""One-sided penalty when batch prediction variance falls below a target fraction."""
function blr_variance_floor_loss(prediction, target;
                                 floor_ratio::Real=0.3, eps::Real=1f-6)
    size(target, 3) > 1 || return zero(eltype(prediction))
    target_centered = target .- mean(target; dims=3)
    target_variance = mean(target_centered .^ 2)
    ratio = blr_batch_variance_ratio(prediction, target; eps=eps)
    active = ifelse(target_variance > eltype(prediction)(eps),
                    one(eltype(prediction)), zero(eltype(prediction)))
    shortfall = max(zero(eltype(prediction)), eltype(prediction)(floor_ratio) - ratio)
    return active * shortfall^2
end

"""
Return the raw and weighted terms that compose `blr_tf_prediction_loss`.

This is intentionally a diagnostic mirror of the production objective. The equivalence is
unit-tested so component-scale reports cannot silently describe a different loss.
"""
function blr_loss_components(prediction, target;
        epoch::Integer=0,
        decay::Real=0.95,
        lambda_tv_t_init::Real=0.05,
        lambda_curv_t_init::Real=0.005,
        lambda_tv_v_init::Real=0.05,
        lambda_curv_v_init::Real=0.005,
        support_weight::Real=10,
        zero_weight::Real=0.1,
        w1_weight::Real=0.2,
        logtail_weight::Real=0.1,
        neg_penalty_weight::Real=1,
        integrated_moment_weight::Real=0.1,
        moment_scale::Real=1,
        contrast_weight::Real=0,
        variance_floor_weight::Real=0,
        variance_floor_ratio::Real=0.3,
        covariance_floor_weight::Real=0,
        covariance_floor_ratio::Real=0.5,
        image_l1_weight::Real=0,
        image_nmse_weight::Real=0,
        lag_marginal_nmse_weight::Real=0,
        lag_marginal_w1_weight::Real=0,
        gradient_match_weight::Real=0,
        curvature_match_weight::Real=0,
        dt_out::Real=1,
        nT_neg::Integer=8)
    primary = BLRModel.primary_tf_output(prediction)
    weights = blr_channel_weights(target)
    residual_squared = (primary .- target) .^ 2
    support = ifelse.(target .> 1f-6, eltype(primary)(support_weight),
                      eltype(primary)(zero_weight))
    lag_difference = primary[2:end, :, :] .- primary[1:end-1, :, :]
    lag_second = primary[3:end, :, :] .- 2 .* primary[2:end-1, :, :] .+
                 primary[1:end-2, :, :]
    per_channel_moment = BLRModel.tf_moment_loss(primary, target;
        dt_out=Float32(dt_out), nT_neg=Int(nT_neg),
        λ_mean=0.3f0, λ_width=0.1f0, λ_skew=0.05f0)
    integrated_moment = BLRModel.tf_moment_loss(
        sum(primary; dims=2), sum(target; dims=2);
        dt_out=Float32(dt_out), nT_neg=Int(nT_neg),
        λ_mean=1f0, λ_width=0.3f0, λ_skew=0.1f0)
    negative_leak = nT_neg > 0 ?
        BLRModel.tf_neg_leak_loss(primary, target; nT_neg=Int(nT_neg)) :
        zero(eltype(primary))
    raw = (
        channel_weighted_mse=mean(weights .* residual_squared),
        support_weighted_mse=mean(weights .* support .* residual_squared),
        lag_tv=mean(weights .* abs.(lag_difference)),
        lag_curvature=mean(weights .* lag_second .^ 2),
        per_channel_moment=per_channel_moment,
        mass_weighted_w1=blr_w1_massweighted(primary, target; dt_out=dt_out),
        logtail=BLRModel.tf_logtail_loss(primary, target; eps=1f-2),
        negative_leak=negative_leak,
        velocity_tv=velocity_tv(primary),
        velocity_curvature=velocity_curvature(primary),
        integrated_moment=integrated_moment,
        batch_contrast=blr_batch_contrast_loss(primary, target),
        variance_floor=blr_variance_floor_loss(
            primary, target; floor_ratio=variance_floor_ratio),
        covariance_floor=blr_covariance_floor_loss(
            primary, target; floor_ratio=covariance_floor_ratio),
        image_l1=blr_image_l1_loss(primary, target; nT_neg=nT_neg),
        image_nmse=blr_image_nmse_loss(primary, target; nT_neg=nT_neg),
        lag_marginal_nmse=blr_lag_marginal_nmse_loss(
            primary, target; nT_neg=nT_neg),
        lag_marginal_w1=blr_lag_marginal_w1_loss(
            primary, target; dt_out=dt_out),
        gradient_match=blr_gradient_match_loss(primary, target; nT_neg=nT_neg),
        curvature_match=blr_curvature_match_loss(primary, target; nT_neg=nT_neg),
    )
    anneal = Float32(decay^epoch)
    weighted = (
        channel_weighted_mse=raw.channel_weighted_mse,
        support_weighted_mse=raw.support_weighted_mse,
        lag_tv=Float32(lambda_tv_t_init) * anneal * raw.lag_tv,
        lag_curvature=Float32(lambda_curv_t_init) * anneal * raw.lag_curvature,
        per_channel_moment=Float32(moment_scale) * raw.per_channel_moment,
        mass_weighted_w1=Float32(w1_weight) * raw.mass_weighted_w1,
        logtail=Float32(logtail_weight) * raw.logtail,
        negative_leak=Float32(neg_penalty_weight) * raw.negative_leak,
        velocity_tv=Float32(lambda_tv_v_init) * anneal * raw.velocity_tv,
        velocity_curvature=Float32(lambda_curv_v_init) * anneal * raw.velocity_curvature,
        integrated_moment=Float32(moment_scale) *
                          Float32(integrated_moment_weight) * raw.integrated_moment,
        batch_contrast=Float32(contrast_weight) * raw.batch_contrast,
        variance_floor=Float32(variance_floor_weight) * raw.variance_floor,
        covariance_floor=Float32(covariance_floor_weight) * raw.covariance_floor,
        image_l1=Float32(image_l1_weight) * raw.image_l1,
        image_nmse=Float32(image_nmse_weight) * raw.image_nmse,
        lag_marginal_nmse=Float32(lag_marginal_nmse_weight) *
                             raw.lag_marginal_nmse,
        lag_marginal_w1=Float32(lag_marginal_w1_weight) * raw.lag_marginal_w1,
        gradient_match=Float32(gradient_match_weight) * raw.gradient_match,
        curvature_match=Float32(curvature_match_weight) * raw.curvature_match,
    )
    return (raw=raw, weighted=weighted, total=reduce(+, values(weighted)))
end

function blr_tf_prediction_loss(prediction, target;
        epoch::Integer=0,
        decay::Real=0.95,
        lambda_tv_t_init::Real=0.05,
        lambda_curv_t_init::Real=0.005,
        lambda_tv_v_init::Real=0.05,
        lambda_curv_v_init::Real=0.005,
        support_weight::Real=10,
        zero_weight::Real=0.1,
        w1_weight::Real=0.2,
        logtail_weight::Real=0.1,
        neg_penalty_weight::Real=1,
        integrated_moment_weight::Real=0.1,
        moment_scale::Real=1,
        contrast_weight::Real=0,
        variance_floor_weight::Real=0,
        variance_floor_ratio::Real=0.3,
        covariance_floor_weight::Real=0,
        covariance_floor_ratio::Real=0.5,
        image_l1_weight::Real=0,
        image_nmse_weight::Real=0,
        lag_marginal_nmse_weight::Real=0,
        lag_marginal_w1_weight::Real=0,
        gradient_match_weight::Real=0,
        curvature_match_weight::Real=0,
        dt_out::Real=1,
        nT_neg::Integer=8)
    primary = BLRModel.primary_tf_output(prediction)
    channel_weights = blr_channel_weights(target)
    anneal = Float32(decay^epoch)
    loss = BLRModel.tf_prediction_loss(prediction, target;
        λ_tv=Float32(lambda_tv_t_init) * anneal,
        λ_curv=Float32(lambda_curv_t_init) * anneal,
        support_weight=Float32(support_weight), zero_weight=Float32(zero_weight),
        moment_mean_weight=Float32(moment_scale) * 0.3f0,
        moment_width_weight=Float32(moment_scale) * 0.1f0,
        moment_skew_weight=Float32(moment_scale) * 0.05f0,
        dt_out=Float32(dt_out), nT_neg=Int(nT_neg),
        band_weight_mode=:mean, band_weights=channel_weights,
        w1_weight=0f0,
        logtail_weight=Float32(logtail_weight),
        neg_penalty_weight=Float32(neg_penalty_weight))
    loss += Float32(w1_weight) *
            blr_w1_massweighted(primary, target; dt_out=dt_out)
    loss += Float32(lambda_tv_v_init) * anneal * velocity_tv(primary)
    loss += Float32(lambda_curv_v_init) * anneal * velocity_curvature(primary)
    if integrated_moment_weight > 0
        pred_integrated = sum(primary; dims=2)
        true_integrated = sum(target; dims=2)
        loss += Float32(moment_scale) * Float32(integrated_moment_weight) *
                BLRModel.tf_moment_loss(
            pred_integrated, true_integrated; dt_out=Float32(dt_out),
            nT_neg=Int(nT_neg), λ_mean=1f0, λ_width=0.3f0, λ_skew=0.1f0)
    end
    if contrast_weight > 0
        loss += Float32(contrast_weight) * blr_batch_contrast_loss(primary, target)
    end
    if variance_floor_weight > 0
        loss += Float32(variance_floor_weight) * blr_variance_floor_loss(
            primary, target; floor_ratio=variance_floor_ratio)
    end
    if covariance_floor_weight > 0
        loss += Float32(covariance_floor_weight) * blr_covariance_floor_loss(
            primary, target; floor_ratio=covariance_floor_ratio)
    end
    if image_l1_weight > 0
        loss += Float32(image_l1_weight) *
                blr_image_l1_loss(primary, target; nT_neg=nT_neg)
    end
    if image_nmse_weight > 0
        loss += Float32(image_nmse_weight) *
                blr_image_nmse_loss(primary, target; nT_neg=nT_neg)
    end
    if lag_marginal_nmse_weight > 0
        loss += Float32(lag_marginal_nmse_weight) *
                blr_lag_marginal_nmse_loss(primary, target; nT_neg=nT_neg)
    end
    if lag_marginal_w1_weight > 0
        loss += Float32(lag_marginal_w1_weight) *
                blr_lag_marginal_w1_loss(primary, target; dt_out=dt_out)
    end
    if gradient_match_weight > 0
        loss += Float32(gradient_match_weight) *
                blr_gradient_match_loss(primary, target; nT_neg=nT_neg)
    end
    if curvature_match_weight > 0
        loss += Float32(curvature_match_weight) *
                blr_curvature_match_loss(primary, target; nT_neg=nT_neg)
    end
    return loss
end

function blr_loss_dual_outputs_scheduled(tf_prediction, driver_prediction,
        y_tf, y_drv, epoch;
        alpha_drv_init::Real=1,
        alpha_drv_min::Real=0.1,
        alpha_drv_decay::Real=0.95,
        kwargs...)
    tf_loss = blr_tf_prediction_loss(tf_prediction, y_tf; epoch=epoch, kwargs...)
    alpha = max(Float32(alpha_drv_min),
                Float32(alpha_drv_init) * Float32(alpha_drv_decay)^Float32(epoch))
    return tf_loss + alpha * driver_loss_equal_samples(driver_prediction, y_drv)
end

function blr_loss_dual_head_scheduled(model, x, y_tf, y_drv, epoch; kwargs...)
    tf_prediction, driver_prediction = model(x)
    return blr_loss_dual_outputs_scheduled(
        tf_prediction, driver_prediction, y_tf, y_drv, epoch; kwargs...)
end

end # module
