"""
lsst_pipeline.py

Python helper module loaded via PyCall. Applies the Rubin/LSST observational
pipeline (cadence downsampling + photometric noise) to dense synthetic lightcurves.

Loaded once at Julia script startup; reused for all samples.
"""

import os
import re

import numpy as np
import pandas as pd
from eztao.ts import addNoise, downsample_byTime

try:
    from eztao.carma import DRW_term
    from eztao.ts import drw_fit
    import celerite
    _DRW_AVAILABLE = True
except Exception:
    _DRW_AVAILABLE = False

try:
    import jax
    import jax.numpy as jnp
    import tinygp
    import jaxopt
    jax.config.update("jax_enable_x64", True)
    _TINYGP_AVAILABLE = True
except Exception:
    _TINYGP_AVAILABLE = False

# -------------------------------------------------------------------------
# LSST photometric noise model constants (Rubin LSE-40 / Weixiang's notebook)
# -------------------------------------------------------------------------
LSST_SIGMA_SYS = {"u": 0.005, "g": 0.005, "r": 0.005, "i": 0.005, "z": 0.005, "y": 0.005}
LSST_GAMMA     = {"u": 0.037, "g": 0.038, "r": 0.039, "i": 0.039, "z": 0.040, "y": 0.040}
LSST_BANDS = ["u", "g", "r", "i", "z", "y"]

# Module-level cadence cache (loaded once on first call)
_cadence_df = None
_cadence_path = None
_template_cache = {}
_loc_cadence_cache = {}


def load_cadence(parquet_path):
    """Load LSST cadence parquet file, caching on first call."""
    global _cadence_df, _cadence_path, _loc_cadence_cache
    if _cadence_df is None or _cadence_path != parquet_path:
        _cadence_df = pd.read_parquet(parquet_path)
        _cadence_path = parquet_path
        _loc_cadence_cache = {}
    return _cadence_df


_MIN_VISITS_PER_BAND = 20


def get_valid_loc_idxs(parquet_path):
    """Return sorted list of loc_idx values with ≥20 visits in every LSST band.

    The DDF parquet has a long tail of sparse-coverage locations (~28% have a
    band with <5 visits) that collapse to near-flat lightcurves after
    convolution. Filtering to all-bands ≥20 removes those cases while keeping
    the full WFD pool essentially intact.
    """
    df = load_cadence(parquet_path)
    counts = df.groupby(["loc_idx", "filter"]).size().unstack(fill_value=0)
    for band in LSST_BANDS:
        if band not in counts.columns:
            counts[band] = 0
    mask = (counts[LSST_BANDS] >= _MIN_VISITS_PER_BAND).all(axis=1)
    return sorted(counts.index[mask].tolist())


def _extract_loc_cadence(parquet_path, loc_idx):
    """Return normalized per-band cadence arrays for one sky location."""
    key = (parquet_path, int(loc_idx))
    if key in _loc_cadence_cache:
        return _loc_cadence_cache[key]

    df = load_cadence(parquet_path)
    cad_loc = df[df["loc_idx"] == loc_idx].copy()
    if len(cad_loc) == 0:
        raise ValueError(f"loc_idx={loc_idx} not found in {parquet_path}")

    t_min_mjd = cad_loc["observationStartMJD"].min()
    band_data = {}
    for band in LSST_BANDS:
        cad_band = cad_loc[cad_loc["filter"] == band].sort_values("observationStartMJD")
        t_band = cad_band["observationStartMJD"].to_numpy(dtype=float) - float(t_min_mjd)
        m5_band = cad_band["fiveSigmaDepth"].to_numpy(dtype=float)
        band_data[band] = {
            "t": t_band,
            "m5": m5_band,
        }

    _loc_cadence_cache[key] = band_data
    return band_data


def _clip_band_schedule(band_times, band_values, t_min, t_max):
    if len(band_times) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    in_range = (band_times >= t_min) & (band_times <= t_max)
    return band_times[in_range], band_values[in_range]


def _coverage_from_band_times(band_times_map, total_days, mask_radius=0.5, grid_step=1.0):
    """Approximate mask occupancy on the 1-day CNN input grid."""
    grid = np.arange(0.0, total_days + 0.5 * grid_step, grid_step, dtype=float)
    if len(grid) == 0:
        return 0.0

    mask = np.zeros((len(LSST_BANDS), len(grid)), dtype=bool)
    for band_i, band in enumerate(LSST_BANDS):
        times = np.asarray(band_times_map.get(band, []), dtype=float)
        if len(times) == 0:
            continue
        for t_obs in times:
            lo = np.searchsorted(grid, t_obs - mask_radius, side="left")
            hi = np.searchsorted(grid, t_obs + mask_radius, side="right")
            if hi > lo:
                mask[band_i, lo:hi] = True

    return float(mask.mean())


def get_loc_mask_coverages(parquet_path, loc_idxs, total_days=3652.5, mask_radius=0.5, grid_step=1.0):
    """Return average CNN-mask occupancy for each loc_idx on the 1-day grid."""
    coverages = []
    for loc_idx in loc_idxs:
        band_data = _extract_loc_cadence(parquet_path, int(loc_idx))
        band_times = {band: band_data[band]["t"] for band in LSST_BANDS}
        coverages.append(
            _coverage_from_band_times(
                band_times, total_days=float(total_days),
                mask_radius=float(mask_radius), grid_step=float(grid_step)
            )
        )
    return np.asarray(coverages, dtype=float)


def build_dense_lsst_cadence(
    parquet_path,
    base_loc_idx,
    donor_loc_idxs,
    target_coverage,
    total_days=3652.5,
    mask_radius=0.5,
    seed=None,
    max_source_locs=12,
):
    """Merge multiple real cadence templates until a target occupancy is reached."""
    rng = np.random.default_rng(seed)
    total_days = float(total_days)
    mask_radius = float(mask_radius)
    target_coverage = float(target_coverage)

    base_loc_idx = int(base_loc_idx)
    source_locs = [base_loc_idx]
    base_data = _extract_loc_cadence(parquet_path, base_loc_idx)

    merged = {
        band: {
            "t": np.asarray(base_data[band]["t"], dtype=float).copy(),
            "m5": np.asarray(base_data[band]["m5"], dtype=float).copy(),
        }
        for band in LSST_BANDS
    }

    current_coverage = _coverage_from_band_times(
        {band: merged[band]["t"] for band in LSST_BANDS},
        total_days,
        mask_radius=mask_radius,
    )

    donor_pool = [int(loc) for loc in donor_loc_idxs if int(loc) != base_loc_idx]
    rng.shuffle(donor_pool)

    while donor_pool and current_coverage + 1e-6 < target_coverage and len(source_locs) < max_source_locs:
        donor_loc_idx = donor_pool.pop()
        donor_data = _extract_loc_cadence(parquet_path, donor_loc_idx)
        donor_times = {band: donor_data[band]["t"] for band in LSST_BANDS}
        donor_coverage = _coverage_from_band_times(
            donor_times, total_days, mask_radius=mask_radius
        )

        deficit = max(0.0, target_coverage - current_coverage)
        if donor_coverage <= 1e-8:
            keep_prob = 1.0
        else:
            keep_prob = min(1.0, max(0.15, 1.25 * deficit / donor_coverage))

        proposal = {}
        for band in LSST_BANDS:
            donor_t = np.asarray(donor_data[band]["t"], dtype=float)
            donor_m5 = np.asarray(donor_data[band]["m5"], dtype=float)
            if len(donor_t) == 0:
                kept_t = donor_t
                kept_m5 = donor_m5
            else:
                keep_mask = rng.random(len(donor_t)) < keep_prob
                if keep_prob >= 0.999:
                    keep_mask[:] = True
                if not np.any(keep_mask):
                    pick = int(rng.integers(len(donor_t)))
                    keep_mask[pick] = True
                kept_t = donor_t[keep_mask]
                kept_m5 = donor_m5[keep_mask]

            merged_t = np.concatenate([merged[band]["t"], kept_t])
            merged_m5 = np.concatenate([merged[band]["m5"], kept_m5])
            if len(merged_t) > 1:
                order = np.argsort(merged_t, kind="mergesort")
                merged_t = merged_t[order]
                merged_m5 = merged_m5[order]
            proposal[band] = {"t": merged_t, "m5": merged_m5}

        proposal_coverage = _coverage_from_band_times(
            {band: proposal[band]["t"] for band in LSST_BANDS},
            total_days,
            mask_radius=mask_radius,
        )

        if proposal_coverage > current_coverage + 1e-6:
            merged = proposal
            current_coverage = proposal_coverage
            source_locs.append(donor_loc_idx)

    result = {
        "base_loc_idx": base_loc_idx,
        "source_loc_idxs": [int(v) for v in source_locs],
        "n_source_locs": int(len(source_locs)),
        "coverage": float(current_coverage),
        "target_coverage": float(target_coverage),
    }
    for band in LSST_BANDS:
        result[band] = {
            "t": np.asarray(merged[band]["t"], dtype=float),
            "m5": np.asarray(merged[band]["m5"], dtype=float),
        }
    return result


def _read_template_band_file(path):
    t = []
    mag = []
    err = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            t.append(float(parts[0]))
            mag.append(float(parts[1]))
            err.append(float(parts[2]))
    return (
        np.asarray(t, dtype=float),
        np.asarray(mag, dtype=float),
        np.asarray(err, dtype=float),
    )


def load_template_cadence(sample_dir):
    """Load text lightcurve templates from a DDF/WFD sample directory."""
    global _template_cache
    if sample_dir in _template_cache:
        return _template_cache[sample_dir]

    pattern = re.compile(r"^(lc_\d+)_([ugrizy])band\.txt$")
    templates = {}
    for fname in os.listdir(sample_dir):
        match = pattern.match(fname)
        if match is None:
            continue
        template_id, band = match.groups()
        t, mag, err = _read_template_band_file(os.path.join(sample_dir, fname))
        templates.setdefault(template_id, {})[band] = {
            "t": t,
            "mag": mag,
            "err": err,
            "mean_mag": float(np.mean(mag)) if len(mag) > 0 else np.nan,
        }

    _template_cache[sample_dir] = templates
    return templates


def get_valid_template_ids(sample_dir):
    """Return sorted template ids for a DDF/WFD sample directory."""
    return sorted(load_template_cadence(sample_dir).keys())


def get_template_mean_mags(sample_dir, template_id):
    """Return per-band mean magnitudes from a stored DDF/WFD sample template."""
    templates = load_template_cadence(sample_dir)
    template = templates[str(template_id)]
    result = {}
    for band in LSST_BANDS:
        if band in template:
            result[band] = float(template[band]["mean_mag"])
        else:
            result[band] = np.nan
    return result


def lsst_sigma(mag, m5, band):
    """Rubin LSST photometric uncertainty (LSE-40 Eq. 5).

    Parameters
    ----------
    mag  : array-like, observed magnitude
    m5   : array-like, per-observation 5-sigma depth
    band : str, filter name (u/g/r/i/z/y)

    Returns
    -------
    sigma : array, total photometric uncertainty (mag)
    """
    x = 10.0 ** (0.4 * (mag - m5))
    sigma_rand_sq = (0.04 - LSST_GAMMA[band]) * x + LSST_GAMMA[band] * x**2
    return np.sqrt(sigma_rand_sq + LSST_SIGMA_SYS[band] ** 2)


def apply_lsst_pipeline(t_dense, lc_dense_bands, mean_mags,
                         parquet_path, loc_idx, noise_seed=None):
    """Apply LSST cadence + noise to dense synthetic lightcurves.

    Parameters
    ----------
    t_dense : array [N]
        Times in days (dense grid, e.g. 60-second cadence).
    lc_dense_bands : array [N x 6]
        Raw magnitude fluctuations centered at 0, columns ordered u,g,r,i,z,y.
        Julia passes this as a Fortran-contiguous numpy array of shape (N, 6)
        via PyCall; the shape check below handles the transposed case.
    mean_mags : dict {band: float}
        Absolute mean magnitude per band to add to fluctuations.
    parquet_path : str
        Path to lsst_cadence.parquet.
    loc_idx : int
        Sky location index (0-974).
    noise_seed : int or None
        Base random seed; per-band seed = noise_seed + band_i * 1000.

    Returns
    -------
    dict {band: {"t", "mag", "mag_clean", "err", "m5",
                 "n_obs", "n_sat", "n_faint"}}
        Per-band arrays (ragged due to varying cadence per band).
    """
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    # Handle Julia column-major layout: if shape is (6, N) instead of (N, 6), transpose
    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    df = load_cadence(parquet_path)
    cad_loc = df[df["loc_idx"] == loc_idx].copy()
    t_min_mjd = cad_loc["observationStartMJD"].min()

    results = {}
    for band_i, band in enumerate(LSST_BANDS):
        cad_band = cad_loc[cad_loc["filter"] == band].sort_values("observationStartMJD")
        t_band = cad_band["observationStartMJD"].values - t_min_mjd
        m5_band = cad_band["fiveSigmaDepth"].values

        # Clip to simulation time window
        in_range = (t_band >= t_dense[0]) & (t_band <= t_dense[-1])
        t_band, m5_band = t_band[in_range], m5_band[in_range]

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]), "mag": np.array([]),
                "mag_clean": np.array([]), "err": np.array([]),
                "m5": np.array([]), "n_obs": 0, "n_sat": 0, "n_faint": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        mag_clean = lc_dense_bands[idx, band_i] + mean_mags[band]

        sigma = lsst_sigma(mag_clean, m5_band, band)
        seed_band = None if noise_seed is None else int(noise_seed + band_i * 1000)
        mag_noisy = addNoise(mag_clean, sigma, seed=seed_band)

        sat_mask   = mag_noisy < 16.0      # saturated (too bright)
        faint_mask = mag_noisy > m5_band   # undetected (below 5-sigma depth)
        valid = ~sat_mask & ~faint_mask

        results[band] = {
            "t":         t_dense[idx][valid],
            "mag":       mag_noisy[valid],
            "mag_clean": mag_clean[valid],
            "err":       sigma[valid],
            "m5":        m5_band[valid],
            "n_obs":  int(np.sum(valid)),
            "n_sat":  int(np.sum(sat_mask)),
            "n_faint": int(np.sum(faint_mask)),
        }

    return results


def apply_lsst_pipeline_from_spec(t_dense, lc_dense_bands, mean_mags, cadence_spec, noise_seed=None):
    """Apply LSST cadence + noise using an explicit per-band cadence specification."""
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    results = {}
    for band_i, band in enumerate(LSST_BANDS):
        band_spec = cadence_spec[band]
        t_band = np.asarray(band_spec["t"], dtype=float)
        m5_band = np.asarray(band_spec["m5"], dtype=float)
        t_band, m5_band = _clip_band_schedule(t_band, m5_band, t_dense[0], t_dense[-1])

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]), "mag": np.array([]),
                "mag_clean": np.array([]), "err": np.array([]),
                "m5": np.array([]), "n_obs": 0, "n_sat": 0, "n_faint": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        mag_clean = lc_dense_bands[idx, band_i] + mean_mags[band]

        sigma = lsst_sigma(mag_clean, m5_band, band)
        seed_band = None if noise_seed is None else int(noise_seed + band_i * 1000)
        mag_noisy = addNoise(mag_clean, sigma, seed=seed_band)

        sat_mask = mag_noisy < 16.0
        faint_mask = mag_noisy > m5_band
        valid = ~sat_mask & ~faint_mask

        results[band] = {
            "t": t_dense[idx][valid],
            "mag": mag_noisy[valid],
            "mag_clean": mag_clean[valid],
            "err": sigma[valid],
            "m5": m5_band[valid],
            "n_obs": int(np.sum(valid)),
            "n_sat": int(np.sum(sat_mask)),
            "n_faint": int(np.sum(faint_mask)),
        }

    return results


def sample_lsst_cadence(t_dense, lc_dense_bands, parquet_path, loc_idx):
    """Sample dense lightcurve fluctuations at Rubin cadence without noise or cuts.

    Parameters
    ----------
    t_dense : array [N]
        Times in days on the dense simulator grid.
    lc_dense_bands : array [N x 6]
        Mean-subtracted magnitude fluctuations, columns ordered u,g,r,i,z,y.
    parquet_path : str
        Path to lsst_cadence.parquet.
    loc_idx : int
        Sky location index.

    Returns
    -------
    dict {band: {"t", "mag_fluc", "m5", "n_visits"}}
        Cadence-sampled clean fluctuations for each band. No photometric noise,
        saturation cut, or faint cut is applied here.
    """
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    df = load_cadence(parquet_path)
    cad_loc = df[df["loc_idx"] == loc_idx].copy()
    t_min_mjd = cad_loc["observationStartMJD"].min()

    results = {}
    for band_i, band in enumerate(LSST_BANDS):
        cad_band = cad_loc[cad_loc["filter"] == band].sort_values("observationStartMJD")
        t_band = cad_band["observationStartMJD"].values - t_min_mjd
        m5_band = cad_band["fiveSigmaDepth"].values

        in_range = (t_band >= t_dense[0]) & (t_band <= t_dense[-1])
        t_band, m5_band = t_band[in_range], m5_band[in_range]

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]),
                "mag_fluc": np.array([]),
                "m5": np.array([]),
                "n_visits": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        results[band] = {
            "t": t_dense[idx],
            "mag_fluc": lc_dense_bands[idx, band_i],
            "m5": m5_band,
            "n_visits": len(idx),
        }

    return results


def sample_lsst_cadence_from_spec(t_dense, lc_dense_bands, cadence_spec):
    """Sample dense fluctuations on an explicit per-band cadence specification."""
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    results = {}
    for band_i, band in enumerate(LSST_BANDS):
        band_spec = cadence_spec[band]
        t_band = np.asarray(band_spec["t"], dtype=float)
        m5_band = np.asarray(band_spec["m5"], dtype=float)
        t_band, m5_band = _clip_band_schedule(t_band, m5_band, t_dense[0], t_dense[-1])

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]),
                "mag_fluc": np.array([]),
                "m5": np.array([]),
                "n_visits": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        results[band] = {
            "t": t_dense[idx],
            "mag_fluc": lc_dense_bands[idx, band_i],
            "m5": m5_band,
            "n_visits": len(idx),
        }

    return results


def sample_template_cadence(t_dense, lc_dense_bands, sample_dir, template_id):
    """Sample dense fluctuations on the cadence of a stored DDF/WFD template."""
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    template = load_template_cadence(sample_dir)[str(template_id)]
    results = {}

    for band_i, band in enumerate(LSST_BANDS):
        band_template = template.get(band)
        if not band_template:
            results[band] = {
                "t": np.array([]),
                "mag_fluc": np.array([]),
                "err": np.array([]),
                "n_visits": 0,
            }
            continue

        t_band = band_template["t"]
        err_band = band_template["err"]
        in_range = (t_band >= t_dense[0]) & (t_band <= t_dense[-1])
        t_band = t_band[in_range]
        err_band = err_band[in_range]

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]),
                "mag_fluc": np.array([]),
                "err": np.array([]),
                "n_visits": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        results[band] = {
            "t": t_dense[idx],
            "mag_fluc": lc_dense_bands[idx, band_i],
            "err": err_band,
            "n_visits": len(idx),
        }

    return results


def apply_template_pipeline(t_dense, lc_dense_bands, mean_mags,
                            sample_dir, template_id, noise_seed=None):
    """Apply DDF/WFD cadence templates using stored times and per-visit errors."""
    t_dense = np.asarray(t_dense, dtype=float)
    lc_dense_bands = np.asarray(lc_dense_bands, dtype=float)

    if lc_dense_bands.ndim == 2 and lc_dense_bands.shape[0] == 6:
        lc_dense_bands = lc_dense_bands.T

    template = load_template_cadence(sample_dir)[str(template_id)]
    results = {}

    for band_i, band in enumerate(LSST_BANDS):
        band_template = template.get(band)
        if not band_template:
            results[band] = {
                "t": np.array([]), "mag": np.array([]),
                "mag_clean": np.array([]), "err": np.array([]),
                "m5": np.array([]), "n_obs": 0, "n_sat": 0, "n_faint": 0,
            }
            continue

        t_band = band_template["t"]
        err_band = band_template["err"]
        in_range = (t_band >= t_dense[0]) & (t_band <= t_dense[-1])
        t_band = t_band[in_range]
        err_band = err_band[in_range]

        if len(t_band) == 0:
            results[band] = {
                "t": np.array([]), "mag": np.array([]),
                "mag_clean": np.array([]), "err": np.array([]),
                "m5": np.array([]), "n_obs": 0, "n_sat": 0, "n_faint": 0,
            }
            continue

        idx = downsample_byTime(t_dense, t_band)
        mag_clean = lc_dense_bands[idx, band_i] + mean_mags[band]
        sigma = np.asarray(err_band, dtype=float)
        seed_band = None if noise_seed is None else int(noise_seed + band_i * 1000)
        mag_noisy = addNoise(mag_clean, sigma, seed=seed_band)

        results[band] = {
            "t": t_dense[idx],
            "mag": mag_noisy,
            "mag_clean": mag_clean,
            "err": sigma,
            "m5": np.full(len(idx), np.nan, dtype=float),
            "n_obs": len(idx),
            "n_sat": 0,
            "n_faint": 0,
        }

    return results


def get_num_locations(parquet_path):
    """Return number of unique sky locations in the cadence file."""
    df = load_cadence(parquet_path)
    return int(df["loc_idx"].nunique())


def get_median_m5(parquet_path, loc_idx):
    """Return median 5-sigma depth per band for a given sky location.

    Returns
    -------
    dict {band: float}  — median m5 per LSST band (u,g,r,i,z,y)
    """
    df = load_cadence(parquet_path)
    cad_loc = df[df["loc_idx"] == loc_idx]
    result = {}
    for band in LSST_BANDS:
        m5 = cad_loc[cad_loc["filter"] == band]["fiveSigmaDepth"].values
        result[band] = float(np.median(m5)) if len(m5) > 0 else 25.0
    return result


def _drw_neg_log_prob(log_params, t_obs, mag_obs, mag_err):
    """Negative log probability of DRW GP. log_params = [log(1/tau), log(sigma)]."""
    kernel = tinygp.kernels.quasisep.Exp(
        scale=jnp.exp(log_params[0]),   # 1/timescale
        sigma=jnp.exp(log_params[1]),   # amplitude
    )
    gp = tinygp.GaussianProcess(kernel, t_obs, diag=mag_err**2, mean=0.0)
    return -gp.log_probability(mag_obs)


_drw_neg_log_prob_jit = None  # lazy-init after jax_enable_x64 is set at import time


def drw_conditional_sample(t_obs, mag_obs, mag_err, t_grid, seed=None):
    """Fit a DRW to sparse observations and draw a conditional GP sample on a dense grid.

    Enables gap-filling that preserves stochastic AGN variability (rather than
    smooth linear interpolation). The output at observed epochs matches the data
    exactly in the GP mean; between epochs, the sample is a statistically valid
    DRW realisation conditioned on the observations.

    Parameters
    ----------
    t_obs   : array [n_obs]  — observation epochs (days)
    mag_obs : array [n_obs]  — observed magnitudes (mean-subtracted recommended)
    mag_err : array [n_obs]  — photometric uncertainties (mag)
    t_grid  : array [nT]     — dense output time grid (days)
    seed    : int or None    — random seed for the conditional draw

    Returns
    -------
    lc_grid : array [nT]  — lightcurve sampled at t_grid

    Falls back to np.interp if fewer than 5 observations or if DRW fit fails.
    """
    global _drw_neg_log_prob_jit

    t_obs   = np.asarray(t_obs,   dtype=float)
    mag_obs = np.asarray(mag_obs, dtype=float)
    mag_err = np.asarray(mag_err, dtype=float)
    t_grid  = np.asarray(t_grid,  dtype=float)
    mag_err = np.clip(mag_err, 1e-4, None)

    # Ensure observations are time-sorted (required by tinygp and np.interp)
    sort_idx = np.argsort(t_obs)
    t_obs, mag_obs, mag_err = t_obs[sort_idx], mag_obs[sort_idx], mag_err[sort_idx]

    if not _TINYGP_AVAILABLE or len(t_obs) < 5:
        return np.interp(t_grid, t_obs, mag_obs)

    try:
        # Lazy JIT compile (after jax_enable_x64 is set at import time)
        if _drw_neg_log_prob_jit is None:
            _drw_neg_log_prob_jit = jax.jit(_drw_neg_log_prob)

        t_jax  = jnp.array(t_obs)
        y_jax  = jnp.array(mag_obs)
        ye_jax = jnp.array(mag_err)

        # Multi-start L-BFGS-B: try a few initial conditions
        rms  = float(np.std(mag_obs))
        span = float(t_obs[-1] - t_obs[0])
        init_guesses = [
            np.array([np.log(1.0 / 300.0), np.log(max(rms, 1e-6))]),
            np.array([np.log(1.0 / 100.0), np.log(max(rms, 1e-6))]),
            np.array([np.log(1.0 / max(span / 3, 10.0)), np.log(max(rms, 1e-6))]),
        ]

        solver = jaxopt.ScipyMinimize(
            fun=_drw_neg_log_prob_jit,
            method="L-BFGS-B",
            maxiter=200,
        )

        best_params, best_val = None, np.inf
        for x0 in init_guesses:
            res = solver.run(jnp.array(x0), t_obs=t_jax, mag_obs=y_jax, mag_err=ye_jax)
            val = float(res.state.fun_val)
            if val < best_val:
                best_val = val
                best_params = np.array(res.params)

        # Clamp fitted parameters to physically reasonable ranges:
        #   tau >= 1 day  (prevents degenerate near-zero timescale)
        #   sigma >= 1e-4 (prevents zero-amplitude kernel)
        # log_params = [log(1/tau), log(sigma)]
        tau_fit = 1.0 / np.exp(best_params[0])
        sigma_fit = np.exp(best_params[1])
        tau_fit = max(tau_fit, 1.0)          # min 1 day
        sigma_fit = max(sigma_fit, 1e-4)     # min amplitude
        best_params[0] = np.log(1.0 / tau_fit)
        best_params[1] = np.log(sigma_fit)

        # Build fitted GP and draw conditional sample
        kernel = tinygp.kernels.quasisep.Exp(
            scale=float(np.exp(best_params[0])),
            sigma=float(np.exp(best_params[1])),
        )
        gp = tinygp.GaussianProcess(kernel, t_jax, diag=ye_jax**2, mean=0.0)
        _, cond_gp = gp.condition(y_jax, jnp.array(t_grid))
        key = jax.random.PRNGKey(int(seed) if seed is not None else 0)
        result = np.array(cond_gp.sample(key))
        if not np.all(np.isfinite(result)):
            return np.interp(t_grid, t_obs, mag_obs)
        return result

    except Exception:
        # Fallback: linear interpolation (extrapolates with boundary values)
        return np.interp(t_grid, t_obs, mag_obs)
