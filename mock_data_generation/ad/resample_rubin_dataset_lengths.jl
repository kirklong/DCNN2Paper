#!/usr/bin/env julia

using JLD2
using Random
using Statistics

const LSST_BANDS = ["u", "g", "r", "i", "z", "y"]
const MASK_RADIUS_DAYS = 0.5

function usage()
    println("""
    Usage:
      julia --project=. mock_data_generation/ad/resample_rubin_dataset_lengths.jl INPUT.jld2 OUTPUT.jld2 [options]

    Resample a Rubin-format JLD2 dataset so each sample keeps a DIFFERENT observation
    span, drawn uniformly from [--min_years, --max_years] and rounded to whole days.

    Options:
      --min_years F    Shortest observation span, years        (default: 1.0)
      --max_years F    Longest observation span, years         (default: 10.0)
      --seed N         RNG seed for the length draws           (default: 42)
      --n_siblings K   Emit K independent length draws per parent object (default: 1)
      --exact_days D   Ignore the distribution and give EVERY sample a span of exactly
                       D days. Used by the round-trip verification against the
                       production trim script (which cuts at MAX_YEARS * 365.25,
                       unrounded — e.g. 1095.75 for 3 years).

    Differences from mock_data_generation/ad/trim_rubin_dataset_length.jl (the template):
    - That script trims GLOBALLY and rewrites the root `times` vector plus
      metadata/total_days + total_years. This one must NOT: per-sample spans differ, so
      the file keeps the full parent grid and only the per-sample observation records are
      truncated. The output stays a valid full-length-grid dataset.
    - `driving_mag` is copied UNTRIMMED. load_rubin_data.jl reconstructs the driving time
      axis as LinRange(0, t_max_days, n_drv) from the GLOBAL t_max_days, so a trimmed
      driving array would be silently stretched across the full span.
    - Each sample gains `sample_obs_span_days` (the contract every downstream step reads)
      and `parent_sample_id`.
    - metadata/variable_obs_span = true marks the file so span-sensitive scripts can refuse
      it rather than silently reporting biased statistics.

    Shared with the template: only input lightcurve support is trimmed (TF targets are
    untouched), per-band `rubin_*_n_obs` and global `metadata/N_obs` are recomputed exactly,
    and `rubin_*_n_sat` / `rubin_*_n_faint` are copied through because rejected-visit
    timestamps are not stored.
    """)
end

numeric_sort(xs) = sort(xs; by=x -> parse(Int, x))

function compute_realized_coverage(band_times::Dict{String, Vector{Float64}}, total_days::Float64;
                                   mask_radius::Float64=MASK_RADIUS_DAYS,
                                   grid_step::Float64=1.0)
    total_days <= 0 && return 0.0
    n_grid = floor(Int, total_days / grid_step) + 1
    n_grid <= 0 && return 0.0

    covered = falses(n_grid)
    for band in LSST_BANDS
        times = get(band_times, band, Float64[])
        for t_obs in times
            lo_idx = clamp(floor(Int, (t_obs - mask_radius) / grid_step) + 1, 1, n_grid)
            hi_idx = clamp(ceil(Int, (t_obs + mask_radius) / grid_step) + 1, 1, n_grid)
            covered[lo_idx:hi_idx] .= true
        end
    end

    return count(covered) / n_grid
end

function trim_vector_to_days(values::AbstractVector, times::AbstractVector{<:Real}, max_days::Float64)
    keep = times .<= (max_days + 1e-8)
    return collect(values[keep]), keep
end

function parse_flag(args, name, default, parser)
    i = findfirst(==(name), args)
    isnothing(i) && return default
    i + 1 <= length(args) || error("$name requires a value")
    return parser(args[i + 1])
end

"""
    print_length_histogram(spans_days)

One-year bins, so a badly seeded or mis-parsed distribution is obvious at a glance.
"""
function print_length_histogram(spans_days::Vector{Float64})
    isempty(spans_days) && return
    lo = floor(Int, minimum(spans_days) / 365.25)
    hi = floor(Int, maximum(spans_days) / 365.25)
    println("  Span histogram (1 yr bins):")
    for b in lo:hi
        n = count(s -> b <= s / 365.25 < b + 1, spans_days)
        b == hi && (n = count(s -> b <= s / 365.25, spans_days))
        n == 0 && continue
        bar = repeat("#", clamp(round(Int, 50 * n / length(spans_days)), 0, 50))
        println("    [$(b), $(b+1)) yr: $(lpad(n, 7))  $bar")
    end
end

function main(args)
    if length(args) < 2 || args[1] in ("-h", "--help")
        usage()
        return 1
    end

    input_path  = args[1]
    output_path = args[2]
    opts        = args[3:end]

    min_years  = parse_flag(opts, "--min_years",  1.0,  x -> parse(Float64, x))
    max_years  = parse_flag(opts, "--max_years",  10.0, x -> parse(Float64, x))
    seed       = parse_flag(opts, "--seed",       42,   x -> parse(Int, x))
    n_siblings = parse_flag(opts, "--n_siblings", 1,    x -> parse(Int, x))
    exact_days = parse_flag(opts, "--exact_days", nothing, x -> parse(Float64, x))

    isfile(input_path) || error("Input file not found: $input_path")
    input_path != output_path || error("Output path must differ from input path")
    n_siblings >= 1 || error("--n_siblings must be >= 1, got $n_siblings")
    if isnothing(exact_days)
        min_years > 0 || error("--min_years must be > 0, got $min_years")
        max_years >= min_years || error("--max_years ($max_years) must be >= --min_years ($min_years)")
    else
        exact_days > 0 || error("--exact_days must be > 0, got $exact_days")
    end

    min_days = min_years * 365.25
    max_days = max_years * 365.25

    jldopen(input_path, "r") do fin
        original_total_days  = Float64(read(fin, "metadata/total_days"))
        original_total_years = Float64(read(fin, "metadata/total_years"))

        span_ceiling = isnothing(exact_days) ? max_days : exact_days
        span_ceiling <= original_total_days + 1e-8 || error(
            "Requested span $(round(span_ceiling / 365.25, digits=3)) yr exceeds dataset span " *
            "$(round(original_total_years, digits=3)) yr"
        )

        sample_keys = numeric_sort(collect(keys(fin["samples"])))
        n_parents   = length(sample_keys)
        n_out       = n_parents * n_siblings
        root_times  = convert(Vector{Float64}, read(fin, "times"))

        rng = MersenneTwister(seed)

        println("Input:            $input_path")
        println("Output:           $output_path")
        println("Parent samples:   $n_parents")
        println("Siblings/parent:  $n_siblings")
        println("Output samples:   $n_out")
        println("Parent span:      $(round(original_total_years, digits=3)) yr ($(round(original_total_days, digits=3)) d)")
        if isnothing(exact_days)
            println("Span draw:        uniform [$(min_years), $(max_years)] yr, rounded to whole days")
            println("Seed:             $seed")
        else
            println("Span draw:        FIXED at $(exact_days) d (--exact_days; round-trip verification mode)")
        end
        println("Grid preserved:   times length $(length(root_times)) (NOT trimmed)")

        isfile(output_path) && rm(output_path)

        total_saved_obs   = 0
        spans_days        = Float64[]
        zero_obs_bands    = 0   # empty after trimming
        zero_obs_inherited = 0  # ...of which were ALREADY empty in the parent

        jldopen(output_path, "w") do fout
            # The root grid and total span describe the GRID, not any individual sample's
            # coverage. Deliberately copied through untrimmed — see usage() above.
            fout["times"] = root_times
            haskey(fin, "λ_array") && (fout["λ_array"] = read(fin, "λ_array"))

            override_keys = Set([
                "N_obs", "n_samples",
                "resample_min_years", "resample_max_years", "resample_seed",
                "resample_n_siblings", "resample_exact_days", "resampled_from_path",
                "resample_notes", "variable_obs_span",
            ])
            for key in keys(fin["metadata"])
                key in override_keys && continue
                fout["metadata/$key"] = read(fin, "metadata/$key")
            end
            fout["metadata/n_samples"]           = n_out
            fout["metadata/resample_min_years"]  = isnothing(exact_days) ? min_years : exact_days / 365.25
            fout["metadata/resample_max_years"]  = isnothing(exact_days) ? max_years : exact_days / 365.25
            fout["metadata/resample_seed"]       = seed
            fout["metadata/resample_n_siblings"] = n_siblings
            fout["metadata/resample_exact_days"] = isnothing(exact_days) ? -1.0 : exact_days
            fout["metadata/resampled_from_path"] = abspath(input_path)
            fout["metadata/variable_obs_span"]   = true
            fout["metadata/resample_notes"] = join([
                "Per-sample observation spans differ; read samples/<i>/sample_obs_span_days.",
                "metadata/total_days and the root `times` vector describe the GRID, not any",
                "sample's coverage, and are inherited from the parent unchanged.",
                "driving_mag is stored UNTRIMMED so the loader's LinRange(0, t_max_days, n_drv)",
                "time-axis reconstruction stays correct.",
                "rubin_*_n_sat / rubin_*_n_faint are inherited from the parent.",
            ], " ")

            if haskey(fin, "crossed_metadata")
                for key in keys(fin["crossed_metadata"])
                    fout["crossed_metadata/$key"] = read(fin, "crossed_metadata/$key")
                end
            end

            out_idx = 0
            for sample_key in sample_keys
                in_prefix     = "samples/$sample_key"
                sample_group  = fin[in_prefix]
                parent_id     = parse(Int, sample_key)

                # Read the parent's band records once, then reuse across siblings.
                parent_times = Dict{String, Vector{Float64}}()
                for band in LSST_BANDS
                    parent_times[band] = convert(Vector{Float64}, read(fin, "$in_prefix/rubin_$(band)_t"))
                end

                for _ in 1:n_siblings
                    out_idx += 1
                    out_prefix = "samples/$out_idx"

                    span = if isnothing(exact_days)
                        round(min_days + rand(rng) * (max_days - min_days))
                    else
                        exact_days
                    end
                    push!(spans_days, span)

                    skip_fields = Set{String}()
                    for band in LSST_BANDS
                        for suffix in ("t", "mag", "mag_clean", "err", "m5", "n_obs", "n_sat", "n_faint")
                            push!(skip_fields, "rubin_$(band)_$(suffix)")
                        end
                    end
                    push!(skip_fields, "rubin_obs_density_realized_coverage")

                    # Everything not explicitly rewritten below is copied verbatim. That
                    # includes every TF field (τ_tf, Ψ_AD, Ψ_contaminated, Ψ_BLR, ...) —
                    # the target is unchanged by construction, which is the entire point of
                    # resampling rather than regenerating. driving_mag is copied here too.
                    for field in keys(sample_group)
                        field in skip_fields && continue
                        fout["$out_prefix/$field"] = read(fin, "$in_prefix/$field")
                    end

                    band_times = Dict{String, Vector{Float64}}()
                    for band in LSST_BANDS
                        t_obs = parent_times[band]
                        trimmed_t, keep = trim_vector_to_days(t_obs, t_obs, span)
                        band_times[band] = trimmed_t
                        fout["$out_prefix/rubin_$(band)_t"] = trimmed_t

                        for suffix in ("mag", "mag_clean", "err", "m5")
                            if haskey(sample_group, "rubin_$(band)_$(suffix)")
                                values = read(fin, "$in_prefix/rubin_$(band)_$(suffix)")
                                fout["$out_prefix/rubin_$(band)_$(suffix)"] = collect(values[keep])
                            end
                        end

                        n_obs = length(trimmed_t)
                        if n_obs == 0
                            zero_obs_bands += 1
                            # Distinguish "this band was always empty" from "trimming
                            # emptied it" — on the va parents ~86% are the former, so
                            # attributing the whole count to short spans is misleading.
                            isempty(t_obs) && (zero_obs_inherited += 1)
                        end
                        fout["$out_prefix/rubin_$(band)_n_obs"] = n_obs
                        for suffix in ("n_sat", "n_faint")
                            if haskey(sample_group, "rubin_$(band)_$(suffix)")
                                fout["$out_prefix/rubin_$(band)_$(suffix)"] = read(fin, "$in_prefix/rubin_$(band)_$(suffix)")
                            end
                        end
                        total_saved_obs += n_obs
                    end

                    if haskey(sample_group, "rubin_obs_density_realized_coverage")
                        fout["$out_prefix/rubin_obs_density_realized_coverage"] =
                            compute_realized_coverage(band_times, span)
                    end

                    # The contract every downstream step reads.
                    fout["$out_prefix/sample_obs_span_days"] = span
                    fout["$out_prefix/parent_sample_id"]     = parent_id
                end
            end

            fout["metadata/N_obs"] = total_saved_obs
        end

        println()
        println("Done. Saved resampled dataset to $output_path")
        println("  metadata/N_obs (recomputed): $total_saved_obs")
        println("  Span min/mean/max: $(round(minimum(spans_days) / 365.25, digits=3)) / " *
                "$(round(mean(spans_days) / 365.25, digits=3)) / " *
                "$(round(maximum(spans_days) / 365.25, digits=3)) yr")
        zero_new = zero_obs_bands - zero_obs_inherited
        n_band_slots = n_out * length(LSST_BANDS)
        println("  Sample-bands with zero observations: $zero_obs_bands / $n_band_slots " *
                "($(round(100 * zero_obs_bands / n_band_slots, digits=2))%)")
        println("      already empty in the parent: $zero_obs_inherited " *
                "($(round(100 * zero_obs_inherited / max(zero_obs_bands, 1), digits=1))% of them)")
        println("      newly emptied by trimming:   $zero_new " *
                "($(round(100 * zero_new / n_band_slots, digits=2))% of all band-slots)")
        print_length_histogram(spans_days)
    end

    return 0
end

exit(main(ARGS))
