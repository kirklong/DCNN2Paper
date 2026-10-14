#!/usr/bin/env julia
#
# Shared guard for scripts whose statistics are only meaningful when every sample in a
# dataset covers the same observation baseline.
#
# mock_data_generation/ad/resample_rubin_dataset_lengths.jl produces files where each sample has its own
# `sample_obs_span_days`. Such a file deliberately keeps the parent's full-length `times`
# vector and `metadata/total_days` / `total_years` — the grid is genuinely 10 years even
# though a given sample may only be observed for one. That is what makes the file loadable
# at a fixed nT, and it is also what makes every "is this a 10-year dataset?" check pass.
#
# Aggregate statistics computed over such a file silently mix baselines: sigma_excess,
# per-band SNR, and `n_obs` all become functions of span first and cadence/physics second.
# Rather than let those numbers be reported as if they were comparable, the affected
# scripts call `assert_uniform_obs_span` and refuse.
#
# Use `--allow-variable-span` on the calling script to override when you genuinely intend
# a span-mixed aggregate.

using JLD2

"""
    is_variable_span(path) -> Bool

True when `path` was written by the length resampler, i.e. its samples have differing
observation baselines. Reads only metadata.
"""
function is_variable_span(path::AbstractString)
    isfile(path) || return false
    return jldopen(path, "r") do f
        haskey(f, "metadata") && haskey(f["metadata"], "variable_obs_span") &&
            Bool(read(f, "metadata/variable_obs_span"))
    end
end

"""
    assert_uniform_obs_span(path, script_name; allow=false)

Error out when `path` mixes observation baselines, unless `allow` is set.
"""
function assert_uniform_obs_span(path::AbstractString, script_name::AbstractString;
                                 allow::Bool=false)
    (allow || !is_variable_span(path)) && return nothing
    error("""
    $script_name aggregates statistics that assume every sample shares one observation baseline.

      $path
      has metadata/variable_obs_span = true — per-sample spans differ (see samples/<i>/sample_obs_span_days).

    Its metadata/total_years describes the GRID, not any sample's coverage, so the usual
    full-baseline checks pass while sigma_excess / SNR / n_obs quietly become measures of
    span rather than of cadence or physics.

    For per-baseline model metrics use diagnostic_length_bins.jl, which conditions on span.
    To aggregate anyway, pass --allow-variable-span.
    """)
end
