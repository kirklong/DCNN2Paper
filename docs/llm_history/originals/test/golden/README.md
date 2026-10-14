# Golden references — pre-migration (PyCall) baseline

Captured 2026-07-24T23:38:03Z on branch `migrate-pythoncall` at commit
`c2dc55c560f024a123634acde15848332209849d` (identical to `main` / tag `pre-pythoncall` at capture time),
under **PyCall 1.96.4** bound to `~/anaconda3/lib/libpython3.12.so.1.0`
(Python 3.12.7), Julia 1.12.1.

The `.jld2` artefacts are **not committed** (~51 MB). They live outside the repo at:

    ~/Documents/research/Dexter/pythoncall_golden

Regenerate with `gen_refs.sh` in that directory, or the commands below.
All runs used `JULIA_NUM_THREADS=1` and completed on attempt 1.

## Shared flags

```
--continuous --n_samples 32 --tau_min 0.5 --tau_max 10.0 --ad_frac 0.5 --exp_frac 0.25
--rubin_pipeline --redshifted --true_ad_redshift --mixed_driving
--blr_fraction 0.3333333333333333 --latent_steps_per_day 24
--simple_neg_lag_fraction 0.05 --simple_chromatic_jitter_sigma 0.05 --observer_balance
```

## References

| ref | distinguishing flags | covers |
|---|---|---|
| R1_ddf | `--cadence_profile ddf --mean_mag_profile ddf --seed 20260724` | apply_lsst_pipeline, sample_lsst_cadence, get_valid_loc_idxs, template fns |
| R2_wfd | `--cadence_profile wfd --mean_mag_profile wfd --seed 20260725` | WFD parquet + templates |
| R3_ddf_dense | R1 + `--dense_obs_frac 1.0` | build_dense_lsst_cadence, apply_lsst_pipeline_from_spec, sample_lsst_cadence_from_spec, the cadence_spec round-trip |

R3 is mandatory: it is the only run exercising the `cadence_spec` path and the
numpy-PCG64 `rng.shuffle(donor_pool)` order dependency (`challenge/lsst_pipeline.py:194-195`).

## SHA256

```
53870110ba5e03c0728595426997677fa2f1913d7586607b42be08ccd51361af  R1_ddf.jld2
442fe932200cf05b47a2afea004eebff330c84ec1ef1297d5a55eac5cb203b64  R2_wfd.jld2
3d691e3ef9bd5a2eafcd4dc8370c69877fd458ab67e212928f42ee1e4e2003d5  R3_ddf_dense.jld2
```

## Stage-2 result: cross-environment divergence is bounded at 3 ULP (accepted)

The migration was validated in two stages so the binding swap and the Python
environment change stayed independent variables.

**Stage 1** — PythonCall bound to the same anaconda Python 3.12.7 that PyCall used.
Bit-identical to the PyCall references: group A 1952/1952, group B 756/756,
metadata 49/49, on all three configurations. Any diff here would have been a
migration mechanics bug; there was none.

**Stage 2** — the committed `CondaPkg.toml` environment (Python 3.11.0,
numpy 1.26.4, pandas 3.0.3) versus the same migrated code at anaconda 3.12.7:

| ref | Float64 elements | diverged | max ULP | max relative diff |
|---|---|---|---|---|
| R1 (DDF)   | 265,957 | 1.07% | 3 | 4.02e-16 |
| R2 (WFD)   | 122,892 | 2.39% | 3 | 4.35e-16 |
| R3 (dense) | 587,247 | 1.24% | 3 | 4.28e-16 |

Bounded at 3 ULP, i.e. ~2x machine epsilon, and confined to `rubin_*_err` plus the
`rubin_*_mag` values derived from them. The cause is `np.sqrt` inside `lsst_sigma`
rounding differently between numpy builds, propagating through eztao's `addNoise`.
Every pure-Julia field is bit-identical and the Julia code is byte-identical
between the two runs, so this is rounding, not logic.

**Accepted deliberately**, 2026-07-24. 4e-16 relative on a ~0.02 mag error is
~1e-17 mag, far below anything the science resolves. Note also that bit-identity
across environments is already unattainable for a much larger reason:
`challenge/ADtransfer.jl:781` `generate_random_BLR_params` takes no rng and draws
all 20 of its parameters from the global task-local RNG, which is never seeded
anywhere — so ~1/3 of samples differ by whole physical parameters between runs at
the same seed, not by last bits. All three comparisons above therefore used
`--blr_fraction 0.0`. Fixing that rng is the change that would actually buy
reproducibility, and it is science-affecting (it changes which BLR parameters a
seed yields), so it is deliberately left as a separate decision.

Caveat if bit-identity is ever required: pinning the numpy *version* is likely not
sufficient, because the same version from a different channel can link a different
BLAS/libm, and sqrt rounding follows the build rather than the version.
