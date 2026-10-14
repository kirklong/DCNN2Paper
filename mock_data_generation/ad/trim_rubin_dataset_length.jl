#!/usr/bin/env julia

using JLD2
using Statistics

const LSST_BANDS = ["u", "g", "r", "i", "z", "y"]
const MASK_RADIUS_DAYS = 0.5

function usage()
    println("""
    Usage:
      julia --project=. mock_data_generation/ad/trim_rubin_dataset_length.jl INPUT.jld2 OUTPUT.jld2 MAX_YEARS

    Trim a Rubin-format JLD2 dataset to the first MAX_YEARS of observations.

    Notes:
    - Only input lightcurve support is trimmed; TF targets are left unchanged.
    - Per-band `rubin_*_n_obs` and global `metadata/N_obs` are recomputed exactly.
    - Aggregate `rubin_*_n_sat` / `rubin_*_n_faint` counts are copied through from
      the parent dataset because rejected-visit timestamps are not stored.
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

function main(args)
    if length(args) != 3
        usage()
        return 1
    end

    input_path = args[1]
    output_path = args[2]
    max_years = parse(Float64, args[3])

    isfile(input_path) || error("Input file not found: $input_path")
    input_path != output_path || error("Output path must differ from input path")
    max_years > 0 || error("MAX_YEARS must be > 0, got $max_years")

    max_days = max_years * 365.25

    jldopen(input_path, "r") do fin
        original_total_days = Float64(read(fin, "metadata/total_days"))
        original_total_years = Float64(read(fin, "metadata/total_years"))
        max_days <= original_total_days + 1e-8 || error(
            "Requested trim span $(round(max_years, digits=3)) yr exceeds dataset span " *
            "$(round(original_total_years, digits=3)) yr"
        )

        sample_keys = numeric_sort(collect(keys(fin["samples"])))
        n_samples = length(sample_keys)
        root_times = convert(Vector{Float64}, read(fin, "times"))
        time_limit_seconds = max_days * 86400.0 + 1e-6
        trimmed_times = root_times[root_times .<= time_limit_seconds]
        isempty(trimmed_times) && error("Trimmed tensor would be empty for MAX_YEARS=$max_years")

        println("Input:           $input_path")
        println("Output:          $output_path")
        println("Samples:         $n_samples")
        println("Original span:   $(round(original_total_years, digits=3)) yr ($(round(original_total_days, digits=3)) d)")
        println("Trimmed span:    $(round(max_years, digits=3)) yr ($(round(max_days, digits=3)) d)")
        println("Input tensor nT: $(length(root_times)) -> $(length(trimmed_times))")

        isfile(output_path) && rm(output_path)

        total_saved_obs = 0

        jldopen(output_path, "w") do fout
            fout["times"] = trimmed_times
            haskey(fin, "λ_array") && (fout["λ_array"] = read(fin, "λ_array"))

            override_keys = Set([
                "N_obs", "n_samples", "total_days", "total_years",
                "trimmed_from_path", "trimmed_from_total_days", "trimmed_from_total_years",
                "trimmed_max_days", "trimmed_max_years", "trim_preserves_sat_faint_counts",
                "trim_notes",
            ])
            for key in keys(fin["metadata"])
                key in override_keys && continue
                fout["metadata/$key"] = read(fin, "metadata/$key")
            end
            fout["metadata/n_samples"] = n_samples
            fout["metadata/total_days"] = max_days
            fout["metadata/total_years"] = max_years
            fout["metadata/trimmed_from_path"] = abspath(input_path)
            fout["metadata/trimmed_from_total_days"] = original_total_days
            fout["metadata/trimmed_from_total_years"] = original_total_years
            fout["metadata/trimmed_max_days"] = max_days
            fout["metadata/trimmed_max_years"] = max_years
            fout["metadata/trim_preserves_sat_faint_counts"] = true
            fout["metadata/trim_notes"] = "rubin_*_n_obs and lightcurve arrays were time-trimmed; rubin_*_n_sat and rubin_*_n_faint remain inherited from the parent file"

            if haskey(fin, "crossed_metadata")
                for key in keys(fin["crossed_metadata"])
                    fout["crossed_metadata/$key"] = read(fin, "crossed_metadata/$key")
                end
            end

            for sample_key in sample_keys
                in_prefix = "samples/$sample_key"
                out_prefix = "samples/$sample_key"
                sample_group = fin[in_prefix]

                skip_fields = Set{String}()
                for band in LSST_BANDS
                    for suffix in ("t", "mag", "mag_clean", "err", "m5", "n_obs", "n_sat", "n_faint")
                        push!(skip_fields, "rubin_$(band)_$(suffix)")
                    end
                end
                push!(skip_fields, "driving_mag")
                push!(skip_fields, "rubin_obs_density_realized_coverage")

                for field in keys(sample_group)
                    field in skip_fields && continue
                    fout["$out_prefix/$field"] = read(fin, "$in_prefix/$field")
                end

                band_times = Dict{String, Vector{Float64}}()
                for band in LSST_BANDS
                    t_path = "$in_prefix/rubin_$(band)_t"
                    t_obs = convert(Vector{Float64}, read(fin, t_path))
                    trimmed_t, keep = trim_vector_to_days(t_obs, t_obs, max_days)
                    band_times[band] = trimmed_t
                    fout["$out_prefix/rubin_$(band)_t"] = trimmed_t

                    for suffix in ("mag", "mag_clean", "err", "m5")
                        field_path = "$in_prefix/rubin_$(band)_$(suffix)"
                        if haskey(sample_group, "rubin_$(band)_$(suffix)")
                            values = read(fin, field_path)
                            fout["$out_prefix/rubin_$(band)_$(suffix)"] = collect(values[keep])
                        end
                    end

                    n_obs = length(trimmed_t)
                    fout["$out_prefix/rubin_$(band)_n_obs"] = n_obs
                    if haskey(sample_group, "rubin_$(band)_n_sat")
                        fout["$out_prefix/rubin_$(band)_n_sat"] = read(fin, "$in_prefix/rubin_$(band)_n_sat")
                    end
                    if haskey(sample_group, "rubin_$(band)_n_faint")
                        fout["$out_prefix/rubin_$(band)_n_faint"] = read(fin, "$in_prefix/rubin_$(band)_n_faint")
                    end
                    total_saved_obs += n_obs
                end

                if haskey(sample_group, "driving_mag")
                    driving_mag = convert(Vector{Float64}, read(fin, "$in_prefix/driving_mag"))
                    trimmed_driving = if isempty(driving_mag)
                        Float64[]
                    else
                        driving_times = collect(LinRange(0.0, original_total_days, length(driving_mag)))
                        trimmed_vals, _ = trim_vector_to_days(driving_mag, driving_times, max_days)
                        trimmed_vals
                    end
                    fout["$out_prefix/driving_mag"] = trimmed_driving
                end

                if haskey(sample_group, "rubin_obs_density_realized_coverage")
                    realized = compute_realized_coverage(band_times, max_days)
                    fout["$out_prefix/rubin_obs_density_realized_coverage"] = realized
                end
            end

            fout["metadata/N_obs"] = total_saved_obs
        end

        println("Done. Saved trimmed dataset to $output_path")
        println("  metadata/N_obs: $total_saved_obs")
    end

    return 0
end

exit(main(ARGS))
