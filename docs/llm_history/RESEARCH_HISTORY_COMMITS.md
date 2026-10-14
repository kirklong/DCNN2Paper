# Commit record for the research history

This file accompanies [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md). The commits it cites live in the private development repository, so their hashes cannot be followed from here. For each cited commit this file preserves the full commit message, its date and co-author trailer, the ledger entries that cite it, and the files it changed. Commits inside a cited range (written `first` … `last` in the history) are included as well.

Changed files are listed by the path they had at the time. Where that file still exists in this repository, the path links to its current location (code, or the preserved copy of an original report under [originals/](originals/)). Unlinked paths were later moved out, retired, or are not part of this release. The `Co-Authored-By` trailer names the Claude model that co-authored the commit; commits without one may still be LLM-implemented (see the *By* line of the citing ledger entry, which also uses Codex session logs). Diffs are not reproduced here, and cluster account identifiers and local paths inside commit messages are masked (e.g. `<user>`, `<scratch>`).

| Commit | Date | Subject | Cited in |
| --- | --- | --- | --- |
| [`caf4075`](#c-caf4075) | 2026-02-16 | checkpoint with working BLR functionality | [A00](RESEARCH_HISTORY.md#a00) |
| [`a3d3daa`](#c-a3d3daa) | 2026-02-16 | update with self-consistent BLR redshift | [A00](RESEARCH_HISTORY.md#a00) |
| [`4593be5`](#c-4593be5) | 2026-02-16 | add CLAUDE.md with project guidance for Claude Code | [A00](RESEARCH_HISTORY.md#a00) |
| [`7588e12`](#c-7588e12) | 2026-02-18 | add Rubin/LSST synthetic observation pipeline and visualization | [A01](RESEARCH_HISTORY.md#a01) |
| [`72703cc`](#c-72703cc) | 2026-02-23 | add batched GPU DRW preprocessing pipeline | [A02](RESEARCH_HISTORY.md#a02) |
| [`062ac7f`](#c-062ac7f) | 2026-02-25 | add --local flag for Alpine HPC supercomputer generalization | [A03](RESEARCH_HISTORY.md#a03) |
| [`7c810e0`](#c-7c810e0) | 2026-03-03 | use SCRIPT_DIR for portable paths in all shell scripts | [A03](RESEARCH_HISTORY.md#a03) |
| [`4fae61b`](#c-4fae61b) | 2026-03-03 | fix conda activate receiving shell $@ on CURC Alpine | [A03](RESEARCH_HISTORY.md#a03) |
| [`d1f4001`](#c-d1f4001) | 2026-03-03 | fix SCRIPT_DIR resolving to SLURM temp dir in all SLURM scripts | [A03](RESEARCH_HISTORY.md#a03) |
| [`9994b52`](#c-9994b52) | 2026-03-03 | set JULIA_DEPOT_PATH explicitly in all SLURM scripts | [A03](RESEARCH_HISTORY.md#a03) |
| [`c7480c1`](#c-c7480c1) | 2026-04-01 | checkpoint: dual-head CNN, weighted loss, DRW cache fix, chromatic TFs | [A02](RESEARCH_HISTORY.md#a02), [A04](RESEARCH_HISTORY.md#a04), [A05](RESEARCH_HISTORY.md#a05) |
| [`c05d4eb`](#c-c05d4eb) | 2026-04-05 | add exponential + AD transfer function support to toy data generation | [A07](RESEARCH_HISTORY.md#a07) |
| [`e02aeb9`](#c-e02aeb9) | 2026-04-06 | checkpoint AD loss + sampling changes before unet decoder experiment | [A08](RESEARCH_HISTORY.md#a08) |
| [`c483f3f`](#c-c483f3f) | 2026-04-07 | checkpoint unet-attn single/dual-head AD results | [A09](RESEARCH_HISTORY.md#a09) |
| [`3a058bc`](#c-3a058bc) | 2026-04-07 | checkpoint trainer fix + sparse U-Net gains before multiscale supervision | [A09](RESEARCH_HISTORY.md#a09) |
| [`75b295c`](#c-75b295c) | 2026-04-08 | checkpoint multiscale-supervision arch + 28k mixed-class dual-head results | [A10](RESEARCH_HISTORY.md#a10) |
| [`be73d75`](#c-be73d75) | 2026-04-10 | Align Rubin generation with native pure TF targets | [A06](RESEARCH_HISTORY.md#a06), [A11](RESEARCH_HISTORY.md#a11) |
| [`4f039f8`](#c-4f039f8) | 2026-04-10 | Parallelize and merge AD pool generation | [A11](RESEARCH_HISTORY.md#a11) |
| [`3dacda0`](#c-3dacda0) | 2026-04-11 | Add W1 diagnostics and Rubin architecture variants | [A12](RESEARCH_HISTORY.md#a12) |
| [`0a9c5c3`](#c-0a9c5c3) | 2026-04-16 | Add Rubin toy-data calibration and bridge experiments | [A13](RESEARCH_HISTORY.md#a13), [A14](RESEARCH_HISTORY.md#a14), [A15](RESEARCH_HISTORY.md#a15) |
| [`b7f9890`](#c-b7f9890) | 2026-04-16 | Add Alpine profile/year generation and training flow | [A16](RESEARCH_HISTORY.md#a16) |
| [`5eb80e8`](#c-5eb80e8) | 2026-04-17 | Allow Alpine scratch overrides for generation assets | [A16](RESEARCH_HISTORY.md#a16) |
| [`241f1b6`](#c-241f1b6) | 2026-04-20 | Add explicit profile training version flags | [A16](RESEARCH_HISTORY.md#a16) |
| [`1f5b6d9`](#c-1f5b6d9) | 2026-04-21 | Preserve TF band ratios during Rubin training | [A17](RESEARCH_HISTORY.md#a17) |
| [`b01e811`](#c-b01e811) | 2026-07-12 | Preserve inter-band TF amplitude ratios in generated CNN targets | [A18](RESEARCH_HISTORY.md#a18) |
| [`fec7013`](#c-fec7013) | 2026-07-12 | Upgrade BroadLineRegions to registered 0.4.0 | [A18](RESEARCH_HISTORY.md#a18) |
| [`67b9c07`](#c-67b9c07) | 2026-07-15 | Gate autostop and checkpointing on W1 metric | [A19](RESEARCH_HISTORY.md#a19) |
| [`281bfc7`](#c-281bfc7) | 2026-07-17 | Add optional per-band loss reweighting (mean / per_sample modes) | [A20](RESEARCH_HISTORY.md#a20) |
| [`e87f6aa`](#c-e87f6aa) | 2026-07-18 | Default --band_weight to per_sample | [A20](RESEARCH_HISTORY.md#a20) |
| [`7183e07`](#c-7183e07) | 2026-07-18 | Add AD-targeted loss terms, continuous chromatic amplitude scaling, and subset analysis tool | [A21](RESEARCH_HISTORY.md#a21) |
| [`5282284`](#c-5282284) | 2026-07-19 | Default the AD-targeted loss terms on (w1=0.2, logtail=0.1, negpen=1.0) | [A21](RESEARCH_HISTORY.md#a21) |
| [`ff9595b`](#c-ff9595b) | 2026-07-19 | Add flow-head core and conditioning cache (Plan 2 Parts A+B) | [A22](RESEARCH_HISTORY.md#a22) |
| [`345d8b2`](#c-345d8b2) | 2026-07-19 | Add flow-head training (Plan 2 Part C); standardized-space dequantization | [A22](RESEARCH_HISTORY.md#a22) |
| [`13742dc`](#c-13742dc) | 2026-07-19 | Stabilize flow sampling: training-envelope clamp + s_max=1.5 (adopt v2) | [A22](RESEARCH_HISTORY.md#a22) |
| [`2bbe635`](#c-2bbe635) | 2026-07-19 | Add flow posterior sampling + SBC calibration harness (Plan 2 Part D) | [A22](RESEARCH_HISTORY.md#a22) |
| [`a5bbbcc`](#c-a5bbbcc) | 2026-07-19 | Add --resume_from/--epoch_offset to flow training; v3 convergence result | [A22](RESEARCH_HISTORY.md#a22) |
| [`f67ee9b`](#c-f67ee9b) | 2026-07-19 | Add dilated couplings (v4) + zero-snap experiment; both Part D verdicts | [A22](RESEARCH_HISTORY.md#a22) |
| [`2417e4e`](#c-2417e4e) | 2026-07-20 | Add flow-head experiment status doc; pause architecture search | [A22](RESEARCH_HISTORY.md#a22) |
| [`1d59ac5`](#c-1d59ac5) | 2026-07-21 | Fix inter-band response amplitudes | [A23](RESEARCH_HISTORY.md#a23) |
| [`c2dc55c`](#c-c2dc55c) | 2026-07-24 | Recentre chromatic amplitude prior and recalibrate variability scales | [A24](RESEARCH_HISTORY.md#a24) |
| [`9698ef4`](#c-9698ef4) | 2026-07-24 | Add golden-reference harness for the PythonCall migration | [A25](RESEARCH_HISTORY.md#a25) |
| [`4d6ecc3`](#c-4d6ecc3) | 2026-07-24 | Add PythonCall and a Julia<->Python boundary test | [A25](RESEARCH_HISTORY.md#a25) |
| [`fdef17b`](#c-fdef17b) | 2026-07-24 | Migrate generate_toy_data.jl to PythonCall | [A25](RESEARCH_HISTORY.md#a25) |
| [`6c4fce2`](#c-6c4fce2) | 2026-07-24 | Migrate challenge/generate_rubin_observations.jl to PythonCall and fix median_m5 typing | [A25](RESEARCH_HISTORY.md#a25) |
| [`30ab215`](#c-30ab215) | 2026-07-24 | Migrate load_rubin_data.jl to PythonCall | [A25](RESEARCH_HISTORY.md#a25) |
| [`5bdc28a`](#c-5bdc28a) | 2026-07-24 | Remove the stale root generate_rubin_observations.jl and lsst_pipeline.py | [A25](RESEARCH_HISTORY.md#a25) |
| [`065da44`](#c-065da44) | 2026-07-24 | Remove the PyCall dependency | [A25](RESEARCH_HISTORY.md#a25) |
| [`5943441`](#c-5943441) | 2026-07-24 | Declare the Python environment via CondaPkg | [A25](RESEARCH_HISTORY.md#a25) |
| [`2ba66d7`](#c-2ba66d7) | 2026-07-24 | Keep Alpine on its own conda env, and document the PythonCall setup | [A25](RESEARCH_HISTORY.md#a25) |
| [`fb59363`](#c-fb59363) | 2026-07-24 | update shell scripts on supercomputer | [A25](RESEARCH_HISTORY.md#a25) |
| [`ac0fc1e`](#c-ac0fc1e) | 2026-07-24 | Stop the boundary test from segfaulting on Alpine's GPU jax | [A25](RESEARCH_HISTORY.md#a25) |
| [`7408421`](#c-7408421) | 2026-07-24 | Apply the jax CPU guard early enough to actually work | [A25](RESEARCH_HISTORY.md#a25) |
| [`d860445`](#c-d860445) | 2026-07-25 | Stop autostop from running out the clock, and add two regularisers | [A25](RESEARCH_HISTORY.md#a25), [A27](RESEARCH_HISTORY.md#a27) |
| [`39730b0`](#c-39730b0) | 2026-07-24 | Make BLR samples reproducible, and stop storing a mismatched Psi_BLR | [A26](RESEARCH_HISTORY.md#a26) |
| [`be82b2f`](#c-be82b2f) | 2026-07-25 | Merge migrate-pythoncall: replace PyCall with PythonCall | [A25](RESEARCH_HISTORY.md#a25) |
| [`d650108`](#c-d650108) | 2026-07-25 | Make the Alpine env shim self-guarding, path-aware, and instantiate the depot | [A25](RESEARCH_HISTORY.md#a25) |
| [`f110855`](#c-f110855) | 2026-07-25 | Merge fix-blr-rng: make BLR samples reproducible and Psi_BLR consistent | [A26](RESEARCH_HISTORY.md#a26) |
| [`dcd0a80`](#c-dcd0a80) | 2026-07-25 | Keep the input augmentation's std on the GPU | [A27](RESEARCH_HISTORY.md#a27) |
| [`75df0c4`](#c-75df0c4) | 2026-07-25 | Source the env shim from SCRIPT_DIR, not from BASH_SOURCE | [A25](RESEARCH_HISTORY.md#a25) |
| [`8d99993`](#c-8d99993) | 2026-07-25 | Set JULIA_DEPOT_PATH in the env shim, before it instantiates | [A25](RESEARCH_HISTORY.md#a25) |
| [`14d2a5b`](#c-14d2a5b) | 2026-07-31 | Add DCNN2_BLR planning document for velocity-resolved BLR RM | [B00](RESEARCH_HISTORY.md#b00) |
| [`2090131`](#c-2090131) | 2026-08-10 | Variable-length inputs: continuous span resampling + absence invariant | [A28](RESEARCH_HISTORY.md#a28) |
| [`11ea7b9`](#c-11ea7b9) | 2026-08-10 | Add run_resample_continuous_datasets.sh Alpine runner | [A28](RESEARCH_HISTORY.md#a28) |
| [`2e74bcb`](#c-2e74bcb) | 2026-08-10 | Add SLURM wrapper for resampling; teach the trainer the 'cont' span | [A28](RESEARCH_HISTORY.md#a28) |
| [`ba060a7`](#c-ba060a7) | 2026-08-10 | Resampler runners: accept CLI flags, not just env vars | [A28](RESEARCH_HISTORY.md#a28) |
| [`957e090`](#c-957e090) | 2026-08-10 | Resampler: attribute empty bands to parent vs trimming | [A28](RESEARCH_HISTORY.md#a28) |
| [`3d14baa`](#c-3d14baa) | 2026-08-11 | Add training-set scaling test (nested subsets, fixed test set) | [A29](RESEARCH_HISTORY.md#a29) |
| [`8ad2527`](#c-8ad2527) | 2026-08-12 | Add scaling-law figure for the paper appendix | [A29](RESEARCH_HISTORY.md#a29) |
| [`4774418`](#c-4774418) | 2026-08-13 | Add cont-vs-specialist head-to-head evaluation | [A30](RESEARCH_HISTORY.md#a30) |
| [`37f3334`](#c-37f3334) | 2026-08-13 | Add a legacy/corrected discriminator for the chromatic area exponent | [A30](RESEARCH_HISTORY.md#a30) |
| [`f80c649`](#c-f80c649) | 2026-08-13 | Require --data_version instead of silently defaulting to v1 | [A30](RESEARCH_HISTORY.md#a30) |
| [`ad61142`](#c-ad61142) | 2026-08-20 | Merge variable-length continuous Rubin pipeline | [A31](RESEARCH_HISTORY.md#a31) |
| [`af1e83e`](#c-af1e83e) | 2026-08-20 | Merge Rubin training-set scaling tests | [A31](RESEARCH_HISTORY.md#a31) |
| [`7e13580`](#c-7e13580) | 2026-09-03 | Add Knigge BLR prediction workflows | [B12](RESEARCH_HISTORY.md#b12) |

<a id="c-caf4075"></a>
### `caf4075` — checkpoint with working BLR functionality

- **Full hash:** `caf4075b0edf20335b93cf0aed1ca31c65e99668`
- **Date:** 2026-02-16
- **Co-authored by:** no trailer
- **Cited in:** [A00](RESEARCH_HISTORY.md#a00) (Starting point)
- **Files changed (5; A added, M modified, D deleted, R renamed):** A [`ADtransfer.jl`](../../src/ad/ADtransfer.jl), A [`driving.jl`](../../src/shared/driving.jl), A `generate_training_data.jl`, A `test_ADtransfer.jl`, A `test_driving.jl`

<a id="c-a3d3daa"></a>
### `a3d3daa` — update with self-consistent BLR redshift

- **Full hash:** `a3d3daada761d0b66b785c98dc34dbd48e443b58`
- **Date:** 2026-02-16
- **Co-authored by:** no trailer
- **Cited in:** [A00](RESEARCH_HISTORY.md#a00) (Starting point)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M [`ADtransfer.jl`](../../src/ad/ADtransfer.jl), M [`driving.jl`](../../src/shared/driving.jl), M `generate_training_data.jl`, A `test_training_generation.jl`

<a id="c-4593be5"></a>
### `4593be5` — add CLAUDE.md with project guidance for Claude Code

- **Full hash:** `4593be5283a0575cbd0e50d224ddb5a169157162`
- **Date:** 2026-02-16
- **Co-authored by:** Claude Opus 4.6
- **Cited in:** [A00](RESEARCH_HISTORY.md#a00) (Starting point)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A `CLAUDE.md`

<a id="c-7588e12"></a>
### `7588e12` — add Rubin/LSST synthetic observation pipeline and visualization

- **Full hash:** `7588e121244e44e3906cbe68a191771be433c674`
- **Date:** 2026-02-18
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A01](RESEARCH_HISTORY.md#a01) (Rubin/LSST synthetic observation pipeline)
- **Files changed (6; A added, M modified, D deleted, R renamed):** A `generate_rubin_observations.jl`, A `generate_test_data.jl`, A `launch_rubin_generation.sh`, A `lsst_pipeline.py`, A [`merge_rubin_jld2.jl`](../../mock_data_generation/ad/merge_rubin_jld2.jl), A `plot_rubin_sample.py`

```text
New files:
- generate_rubin_observations.jl: end-to-end pipeline that generates theory
  lightcurves and immediately applies Weixiang's LSST cadence + noise model.
  Stores only downsampled noisy observations + TFs + driving + parameters;
  reprocessed_mag is never written to disk.
- lsst_pipeline.py: Python module (loaded via PyCall) implementing the Rubin
  photometric noise model (LSE-40) and cadence downsampling via eztao.
- launch_rubin_generation.sh: parallel shard launcher across N Julia processes.
- merge_rubin_jld2.jl: merges shard JLD2 files into a single dataset.
- generate_test_data.jl: test data pipeline (single-sample generator, progress
  meter, exponential redshift sampling) reused by the Rubin pipeline.
- plot_rubin_sample.py: 3-panel visualization — dense reconstructed lightcurves
  at 1/day cadence (Panel 1), Rubin noisy observations in actual magnitudes
  (Panel 2), transfer functions with BLR overlay (Panel 3).
```

<a id="c-72703cc"></a>
### `72703cc` — add batched GPU DRW preprocessing pipeline

- **Full hash:** `72703cc656bc6b2f7e8a45c5817b243e7bafbc63`
- **Date:** 2026-02-23
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A02](RESEARCH_HISTORY.md#a02) (GPU DRW gap-filling cache)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A `preprocess_drw.py`

```text
challenge/preprocess_drw.py: standalone script that batch-fits DRW parameters
and draws conditional samples for all lightcurves in a JLD2, writing an HDF5
cache consumed by load_rubin_data.jl (drw_cache= kwarg) to replace 180K serial
PyCall calls during training.

- Optimizer: Adam + lax.scan (O(1) XLA compile) replaces jaxopt.LBFGS
  (lax.while_loop caused 10+ min compilation hangs on shape changes)
- Sampling: Matheron pathwise conditioning O(N+M) replaces dense cond.sample()
  which OOM'd; sampling rate ~700 items/s vs fitting ~10 items/s
- Warm-up uses actual (batch_size, max_obs) shapes to prevent XLA recompilation
- Output: drw_lc (n_samples, n_bands, n_augment, nT), obs_mask, tau_fit, sigma_fit
```

<a id="c-062ac7f"></a>
### `062ac7f` — add --local flag for Alpine HPC supercomputer generalization

- **Full hash:** `062ac7f6c9ca95fbe053c0b9d75b864a325b9cf7`
- **Date:** 2026-02-25
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A03](RESEARCH_HISTORY.md#a03) (Alpine HPC generalization)
- **Files changed (5; A added, M modified, D deleted, R renamed):** A `challenge/launch_rubin_generation.sh`, M `challenge/preprocess_drw.py`, M `smoke_test_rubin.jl`, A `supercomputer_installation.txt`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
All entry-point scripts now accept --local false to switch to A100
supercomputer defaults: larger batch sizes (2048/512 DRW, 256 training),
more CNN channels (64 vs 32), scratch-based output paths, and 32 threads.
Local behavior (--local true, the default) is unchanged.

Changes:
- challenge/preprocess_drw.py: --local flag, batch_size 256→2048,
  sample_batch_size 64→512, XLA_MEM_FRACTION=0.9 on supercomputer
- train_rubin.jl: --local flag, nBatch 64→256, maxChannels 32→64,
  save_dir defaults to <scratch>/rubin_models/
- smoke_test_rubin.jl: fix hardcoded ~ path, --local flag,
  nBatch 4→16, mode-aware DRW batch sizes and saveDir
- challenge/launch_rubin_generation.sh: LOCAL as 5th arg, N_PROC 8→32,
  JULIA_NUM_THREADS 8→32, scratch paths, SLURM usage note
- supercomputer_installation.txt: step-by-step Alpine HPC setup guide
  (Julia/Python env, data copy, SLURM job scripts for all pipeline stages)
```

<a id="c-7c810e0"></a>
### `7c810e0` — use SCRIPT_DIR for portable paths in all shell scripts

- **Full hash:** `7c810e0b4b83af087d426819f62988d3eff6fe23`
- **Date:** 2026-03-03
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A03](RESEARCH_HISTORY.md#a03) (Alpine HPC generalization)
- **Files changed (6; A added, M modified, D deleted, R renamed):** M `challenge/launch_rubin_generation.sh`, M `launch_rubin_generation.sh`, M `run_generate_50k.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M `run_training.sh`

```text
Replace hardcoded /home/<user>/DCNN2 paths and --project=/home/...
with SCRIPT_DIR="$(dirname "$0")" so scripts work from any directory
on both local and supercomputer without modification.
```

<a id="c-4fae61b"></a>
### `4fae61b` — fix conda activate receiving shell $@ on CURC Alpine

- **Full hash:** `4fae61b7295d06e97be680f50dff638e150380ff`
- **Date:** 2026-03-03
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A03](RESEARCH_HISTORY.md#a03) (Alpine HPC generalization)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M `run_generate_50k.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M `run_training.sh`

```text
CURC's conda shell function forwards the surrounding shell's positional
parameters to conda's Python backend, causing "activate does not accept
more than one argument" errors when sbatch scripts have positional args.

Fix: save any needed extra args to named variables/arrays first, then
call `set --` to clear positional params before sourcing conda and
running `conda activate`.

- run_train.sh: capture \${@:4} into EXTRA_ARGS array before set --
- run_training.sh: \$1 already saved to CACHE before set --
- run_preprocess_50k.sh: defensive set -- (no positional args)
- run_generate_50k.sh: defensive set -- (no positional args)
```

<a id="c-d1f4001"></a>
### `d1f4001` — fix SCRIPT_DIR resolving to SLURM temp dir in all SLURM scripts

- **Full hash:** `d1f40013ec262fe81207c8b4e73e1eddda02ce1a`
- **Date:** 2026-03-03
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A03](RESEARCH_HISTORY.md#a03) (Alpine HPC generalization)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M `run_generate_50k.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M `run_training.sh`

```text
SLURM copies submitted scripts to /var/spool/slurmd/job<ID>/ before
execution, so dirname "$0" pointed to that temp dir instead of the repo.
Use SLURM_SUBMIT_DIR (the directory where sbatch was called) with a
local fallback via BASH_SOURCE[0].
```

<a id="c-9994b52"></a>
### `9994b52` — set JULIA_DEPOT_PATH explicitly in all SLURM scripts

- **Full hash:** `9994b522d3cc2a492f239941a1572c42658b2c83`
- **Date:** 2026-03-03
- **Co-authored by:** Claude Sonnet 4.6
- **Cited in:** [A03](RESEARCH_HISTORY.md#a03) (Alpine HPC generalization)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M `run_generate_50k.sh`, M `run_train.sh`, M `run_training.sh`

```text
SLURM batch jobs don't source .bashrc, so the depot path must be
set in the script itself to reliably find packages on Alpine.
```

<a id="c-c7480c1"></a>
### `c7480c1` — checkpoint: dual-head CNN, weighted loss, DRW cache fix, chromatic TFs

- **Full hash:** `c7480c15e606a11841941d99725e534fbc6ef45d`
- **Date:** 2026-04-01
- **Co-authored by:** Claude Opus 4.6
- **Cited in:** [A02](RESEARCH_HISTORY.md#a02) (GPU DRW gap-filling cache); [A04](RESEARCH_HISTORY.md#a04) (Plateau diagnosis: truncated output and support-weighted loss); [A05](RESEARCH_HISTORY.md#a05) (Chromatic TFs and dual-head CNN)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
All accumulated changes before architectural refactor to shorter output:
- DualHeadCNN with shared encoder + TF/driving decoders
- loss_weighted_smooth with support/zero weighting + TV/curvature
- elu activations replacing relu to prevent dead-neuron collapse
- chromatic TF generation with lambda^(4/3) scaling
- DRW cache bug fixes (kernel scale, tinygp condition unpacking)
- loadRubinData: nT_out truncation, y_scale, use_drw, dt_out param stub
- train_rubin.jl: --no_dual_head, --no_drw, --no_color flags
- smoke_test_rubin.jl: updated for new API
```

<a id="c-c05d4eb"></a>
### `c05d4eb` — add exponential + AD transfer function support to toy data generation

- **Full hash:** `c05d4eb59665316a3829da9f27c469e01fb66b02`
- **Date:** 2026-04-05
- **Co-authored by:** Claude Opus 4.6
- **Cited in:** [A07](RESEARCH_HISTORY.md#a07) (Mixed-class toy generator)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl)

```text
Extends generate_toy_data.jl with --exp_frac and --ad_frac flags for
mixed-shape training data. Exponential TFs use shifted decay with
chromatic λ^(4/3) scaling. AD TFs use Novikov-Thorne model via
ADtransfer.jl with rejection sampling, histogram smoothing (σ=0.5d),
and physical parameter constraints.

Model trains well on Gaussian/exponential mix (corr=0.98) but struggles
with AD TFs at sparse Rubin cadence (corr=0.86), likely due to decoder
receptive field limitations vs the extended AD TF structure.
```

<a id="c-e02aeb9"></a>
### `e02aeb9` — checkpoint AD loss + sampling changes before unet decoder experiment

- **Full hash:** `e02aeb9120e00cf86e15b553957668eaef411dfe`
- **Date:** 2026-04-06
- **Co-authored by:** no trailer
- **Cited in:** [A08](RESEARCH_HISTORY.md#a08) (Delay-balanced AD sampling and moment-aware loss)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Checkpoint restore point before the DCNN U-Net/cross-attention decoder experiment.

Compared to the last commit:
- balance AD toy-data sampling across mean-delay bins and add CLI controls for balanced vs uniform pool draws
- expand the single-head and dual-head TF decoders and add weighted TF losses that keep plain MSE while penalizing mean-delay, width, and skew mismatches
- thread the new loss weights through training config/CLI handling and persist explicit train/val loss histories for saved runs
```

<a id="c-c483f3f"></a>
### `c483f3f` — checkpoint unet-attn single/dual-head AD results

- **Full hash:** `c483f3f82f77374a58b9d3c75da81050651b7361`
- **Date:** 2026-04-07
- **Co-authored by:** no trailer
- **Cited in:** [A09](RESEARCH_HISTORY.md#a09) (U-Net cross-attention decoder)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M `diagnostic_toy.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Add the opt-in unet_attn architecture and training/config plumbing, extend toy diagnostics to load baseline vs unet and single- vs dual-head checkpoints, and checkpoint this state because the sparse balanced AD runs are already performing well in both single-head and dual-head modes before the next progressive lag-space decoder experiment.
```

<a id="c-3a058bc"></a>
### `3a058bc` — checkpoint trainer fix + sparse U-Net gains before multiscale supervision

- **Full hash:** `3a058bc9a3df1780f8cc8aba81e377dad39c8eeb`
- **Date:** 2026-04-07
- **Co-authored by:** no trailer
- **Cited in:** [A09](RESEARCH_HISTORY.md#a09) (U-Net cross-attention decoder)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Fix the plateau/LR-reduction logic so single- and dual-head runs continue after a reduced learning rate instead of reverting immediately. Raise the default mean-lag moment weight slightly, then rerun the best sparse U-Net variants and confirm better late-training behavior, stronger long-lag recovery in single-head, and a new best sparse dual-head result.
```

<a id="c-75b295c"></a>
### `75b295c` — checkpoint multiscale-supervision arch + 28k mixed-class dual-head results

- **Full hash:** `75b295c5188649e3fe677c3563a50671c6ee73c3`
- **Date:** 2026-04-08
- **Co-authored by:** Claude Opus 4.6
- **Cited in:** [A10](RESEARCH_HISTORY.md#a10) (Progressive multiscale attention decoder)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M `diagnostic_toy.jl`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Architecture / training (Codex working tree):
- DCNN.jl: ProgressiveUNetLagDecoderMultiscale auxiliary heads at intermediate
  decoder stages (weights 0.1/0.25/0.5, mean-loss aux scale 0.5)
- DCNN.jl: tf_moment_loss directly penalizes (mean, width, skew) of TF
- diagnostic_toy.jl: load_dual_head support, single/dual auto-detection
- train_rubin.jl: --arch unet_attn_prog_tuned_ms + ensemble eval wraps
  primary_tf_output() to handle the new TFPredictionBundle return type

Fixes from this session:
- train_rubin.jl: top-level "DRW cache: (none — live PyCall)" print was a lie
  whenever --no_drw was passed. Replaced with a real three-way print so the
  log unambiguously shows linear-interp / live-PyCall / cache.
- generate_toy_data.jl: "Train with:" hint was missing --no_drw, which is
  required for toy data (no Python LSST sampler available). Added the flag
  plus a one-line explanation. This is what Codex was hitting when training
  on toy data wouldn't start on GPU.

Headline metric — 28k mixed (50% AD + 25% Gaussian + 25% exp), Rubin sparse
cadence, dual-head unet_attn_prog_tuned_ms vs prior best (v4 14k AD-only):

  metric            v4 14k dual_ms     28k mixed dual_ms
  MAE (days)             0.64                 0.56
  correlation            0.948                0.962
  std residual           0.84                 0.74

The doubled dataset + heterogeneous TF classes gave clean gains across the
board, confirming the model was data-limited at 14k and that mixing Gaussian
and exponential samples in with AD does not hurt AD recovery — likely helps
the encoder learn delay structure that transfers across shapes.
```

<a id="c-be73d75"></a>
### `be73d75` — Align Rubin generation with native pure TF targets

- **Full hash:** `be73d751b0f2b5313dccc652e117549ebc2a5b33`
- **Date:** 2026-04-10
- **Co-authored by:** no trailer
- **Cited in:** [A06](RESEARCH_HISTORY.md#a06) (Mean-prediction collapse investigation); [A11](RESEARCH_HISTORY.md#a11) (Pure-Ψ_AD targets on the full output grid)
- **Files changed (14; A added, M modified, D deleted, R renamed):** M [`ADtransfer.jl`](../../src/ad/ADtransfer.jl), A [`DCBLR/KoristaGoad2019DCBLRFluxFraction_extracted.csv`](../../DCBLR/KoristaGoad2019DCBLRFluxFraction_extracted.csv), A [`RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md`](originals/RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md), M [`challenge/ADtransfer.jl`](../../src/ad/ADtransfer.jl), A `challenge/build_ad_pool.jl`, A `challenge/generate_crossed_pools.jl`, M `challenge/generate_rubin_observations.jl`, M `challenge/generate_test_data.jl`, M `challenge/launch_rubin_generation.sh`, M `challenge/test_training_generation.jl`, M `generate_test_data.jl`, M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), M `test_training_generation.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Store native pure transfer functions, add balanced AD pool generation, update Rubin loading/training target selection, and include the required DCBLR fraction data plus current implementation notes.
```

<a id="c-4f039f8"></a>
### `4f039f8` — Parallelize and merge AD pool generation

- **Full hash:** `4f039f8b2fb08a08c340c7af3f920dc220784c1d`
- **Date:** 2026-04-10
- **Co-authored by:** no trailer
- **Cited in:** [A11](RESEARCH_HISTORY.md#a11) (Pure-Ψ_AD targets on the full output grid)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M `challenge/launch_rubin_generation.sh`, A `challenge/merge_ad_pool.jl`

<a id="c-3dacda0"></a>
### `3dacda0` — Add W1 diagnostics and Rubin architecture variants

- **Full hash:** `3dacda05574101cde7b77ccbd69c9d66c7658869`
- **Date:** 2026-04-11
- **Co-authored by:** no trailer
- **Cited in:** [A12](RESEARCH_HISTORY.md#a12) (Fixed W1 metric during training)
- **Files changed (5; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), A [`RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md`](originals/RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md), M `diagnostic_plots.jl`, M `run_diagnostics.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Track a fixed TF W1 metric during training, save it with loss history, and show it alongside scheduled loss in the live Unicode progress view. Update the plotting/report scripts to load architecture-specific checkpoints and include mean-delay scatter diagnostics. Add architecture investigation notes plus two Rubin decoder variants: a small-kernel late-decoder ablation and a coarse32 bottleneck schedule that restores the original late decoder while testing a stronger coarse-to-fine path.
```

<a id="c-0a9c5c3"></a>
### `0a9c5c3` — Add Rubin toy-data calibration and bridge experiments

- **Full hash:** `0a9c5c34abf320fa5f2947573205d5cafc2011be`
- **Date:** 2026-04-16
- **Co-authored by:** no trailer
- **Cited in:** [A13](RESEARCH_HISTORY.md#a13) (Toy-versus-realistic bridge experiments); [A14](RESEARCH_HISTORY.md#a14) (WFD/DDF realism calibration); [A15](RESEARCH_HISTORY.md#a15) (Mixed-density cadence curriculum)
- **Files changed (16; A added, M modified, D deleted, R renamed):** A [`RUBIN_SUBDAY_TIMING_PLAN.md`](originals/RUBIN_SUBDAY_TIMING_PLAN.md), A `challenge/build_sample_cadence_parquet.py`, A `challenge/calibrate_variability_targets.jl`, A `challenge/compare_training_vs_samples.jl`, M `challenge/lsst_pipeline.py`, A `challenge/subset_rubin_jld2.jl`, A [`challenge/training_data_differences.md`](originals/challenge/training_data_differences.md), A `challenge/variability_targets_summary.csv`, M `diagnostic_toy.jl`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), A `run_toy_rubin_parquet_14k_redshifted_mixeddriving_blr_only.sh`, A `run_toy_rubin_parquet_28k.sh`, A `run_toy_rubin_parquet_28k_trueadredshift_mixeddriving_blr.sh`, A `run_toy_rubin_parquet_28k_wfd_mixeddensity.sh`, A `run_toy_rubin_wfd_ddf_14k.sh`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Checkpoint the recent WFD/DDF toy-data work between the previous commit and now.\n\nIncludes:\n- empirical WFD/DDF variability and magnitude calibration utilities and summaries\n- generator and pipeline updates for realistic Rubin toy data, including mixed-density cadence support\n- staged training support for mixed/native subsets and updated diagnostics with full-output TF insets\n- launch scripts for BLR-only, true-AD redshift, WFD/DDF, and mixed-density bridge experiments\n- notes documenting sub-day timing concerns and the current training-data differences
```

<a id="c-b7f9890"></a>
### `b7f9890` — Add Alpine profile/year generation and training flow

- **Full hash:** `b7f98901dac56dfd2133c7eaacfe27ee153afd3a`
- **Date:** 2026-04-16
- **Co-authored by:** no trailer
- **Cited in:** [A16](RESEARCH_HISTORY.md#a16) (Survey-profile and baseline workflow)
- **Files changed (8; A added, M modified, D deleted, R renamed):** A [`challenge/trim_rubin_dataset_length.jl`](../../mock_data_generation/ad/trim_rubin_dataset_length.jl), M `diagnostic_toy.jl`, M `run_diagnostics.jl`, A `run_generate_ddf_datasets.sh`, A [`run_generate_profile_datasets.sh`](../../mock_data_generation/ad/run_generate_profile_datasets.sh), A `run_generate_wfd_datasets.sh`, A [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

<a id="c-5eb80e8"></a>
### `5eb80e8` — Allow Alpine scratch overrides for generation assets

- **Full hash:** `5eb80e8f031e39b2cdb6b32a4a1db19fc493bc34`
- **Date:** 2026-04-17
- **Co-authored by:** no trailer
- **Cited in:** [A16](RESEARCH_HISTORY.md#a16) (Survey-profile and baseline workflow)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`

<a id="c-241f1b6"></a>
### `241f1b6` — Add explicit profile training version flags

- **Full hash:** `241f1b6a244b04314d8ab261e60c6ecf3ab21ecf`
- **Date:** 2026-04-20
- **Co-authored by:** no trailer
- **Cited in:** [A16](RESEARCH_HISTORY.md#a16) (Survey-profile and baseline workflow)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh)

<a id="c-1f5b6d9"></a>
### `1f5b6d9` — Preserve TF band ratios during Rubin training

- **Full hash:** `1f5b6d951cac6ce386a01422ae3a12043af0b454`
- **Date:** 2026-04-21
- **Co-authored by:** no trailer
- **Cited in:** [A17](RESEARCH_HISTORY.md#a17) (Critical target-normalization bug, loader fix)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

<a id="c-b01e811"></a>
### `b01e811` — Preserve inter-band TF amplitude ratios in generated CNN targets

- **Full hash:** `b01e81186bd3c7e9231958a8be6d95645576b091`
- **Date:** 2026-07-12
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A18](RESEARCH_HISTORY.md#a18) (Ratio-preserving targets at generation)
- **Files changed (21; A added, M modified, D deleted, R renamed):** M `PROJECT_STATE.md`, M [`RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md`](originals/RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md), A [`RUBIN_CRITICAL_NORMALIZATION_FIX.md`](originals/RUBIN_CRITICAL_NORMALIZATION_FIX.md), M [`RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md`](originals/RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md), M [`RUBIN_SUBDAY_TIMING_PLAN.md`](originals/RUBIN_SUBDAY_TIMING_PLAN.md), M [`challenge/ADtransfer.jl`](../../src/ad/ADtransfer.jl), M `challenge/CLAUDE.md`, A `challenge/check_tf_normalization.jl`, M `challenge/generate_crossed_pools.jl`, M `challenge/generate_rubin_observations.jl`, M `challenge/generate_test_data.jl`, M [`challenge/training_data_differences.md`](originals/challenge/training_data_differences.md), M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), D `launch_rubin_generation.sh`, M `old_planning_files/PLAN.txt`, M [`old_planning_files/auxiliary_head_plan.md`](originals/old_planning_files/auxiliary_head_plan.md), M [`old_planning_files/chromatic_tfs_and_driving_head.md`](originals/old_planning_files/chromatic_tfs_and_driving_head.md), M [`old_planning_files/diagnostic_notes.txt`](originals/old_planning_files/diagnostic_notes.txt), M [`old_planning_files/plan_3_12_vsCode.md`](originals/old_planning_files/plan_3_12_vsCode.md), M [`old_planning_files/plan_color_channels_and_refband_norm.md`](originals/old_planning_files/plan_color_channels_and_refband_norm.md), M `smoke_test_rubin.jl`

```text
Fixes the critical normalization bug (RUBIN_CRITICAL_NORMALIZATION_FIX.md):
stored transfer-function targets were per-band normalized, erasing the
inter-band amplitude ratios the model is supposed to learn. The 2026-04-21
loader fix could not help because the ratios were already absent from disk.

- ADtransfer.jl (root cause for AD TFs): stop dividing the response weight
  map by the per-band total before binning; accumulate absolute dB_nu/dT
  response so band ratios reflect the disk's F_nu response spectrum, then
  reference-band (u) normalize the whole matrix. mean_time_delay now
  normalizes per band internally.
- generate_test_data.jl / generate_crossed_pools.jl / generate_toy_data.jl:
  stored Psi_AD targets use normalize_tf_reference_band! (u sums to 1,
  ratios preserved); normalize_tf_columns! is now kernel-only and convolution
  gets a separate per-band sum=1 copy. Simple shapes keep unit-peak bands so
  their amplitude ratio tracks the lambda^(4/3) chromatic stretch.
- BLR: stored Psi_contaminated is rebuilt via contaminated_target_from_kernel
  (T_b = A_b / (1 - f_b), u-anchored); BLR_contaminate output remains a
  convolution kernel.
- New challenge/check_tf_normalization.jl gates datasets (exits nonzero on
  ratio-flattened files); smoke_test_rubin.jl Step 4 asserts ratio structure;
  generators record metadata/target_normalization = "reference_band_u".
- Docs updated; root launch_rubin_generation.sh removed (challenge/ copy is
  canonical).

All pre-existing datasets, AD pools, and trained models were generated with
flattened ratios and must be regenerated before scientific training.
```

<a id="c-fec7013"></a>
### `fec7013` — Upgrade BroadLineRegions to registered 0.4.0

- **Full hash:** `fec7013d54a5458165fa6dd73afce696e4d08fe2`
- **Date:** 2026-07-12
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A18](RESEARCH_HISTORY.md#a18) (Ratio-preserving targets at generation)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`Manifest.toml`](../../Manifest.toml)

```text
Pin bump from 0.1.3 requested for speed: 1.8-4.5x faster per BLR TF call,
plus a CUDA extension precompiled against the project's CUDA.jl. Verified
bit-identical DiskWind and cloud transfer functions vs 0.1.3 (max abs diff
~4e-18, corr 1.0) and sample-for-sample identical stored targets on the
seeded 100-sample WFD production smoke, which also runs crash-free
(the earlier PyCall/GC segfaults came from the global environment
dev-linking a post-0.4.0 work-in-progress BLR checkout, not from 0.4.0).
```

<a id="c-67b9c07"></a>
### `67b9c07` — Gate autostop and checkpointing on W1 metric

- **Full hash:** `67b9c07c765dc8a1b7dd7dc2728043b53812feef`
- **Date:** 2026-07-15
- **Co-authored by:** Claude Opus 4.8
- **Cited in:** [A19](RESEARCH_HISTORY.md#a19) (W1-gated autostop and checkpointing)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Early stopping, LR-reduction, and best-checkpoint selection previously
keyed off the training loss, which is a non-stationary objective (the
weighted/smoothness and dual-head driving terms are decayed on a per-epoch
schedule) and mixes TF quality with regularizers and the driving head.
Comparing loss across epochs is therefore apples-to-oranges and can train
well past the best transfer-function fit.

Switch both trainers (trainModel_dual! and trainModel!) to gate on the
validation W1 distance — a fixed, physically-meaningful metric — via a new
autostop_metric kwarg (default "w1"). Falls back to loss when W1 is not
tracked or when autostop_metric="loss". Plateau detection and best-epoch
checkpointing both use the selected metric; W1 uses a relative
no-improvement margin (loss keeps its historical absolute 1e-5). Checkpoint
selection is NaN-guarded.

train_rubin.jl exposes --autostop_metric w1|loss (default w1), echoed in the
run header, persisted to training_config.jld2, and restored on --resume_from.
```

<a id="c-281bfc7"></a>
### `281bfc7` — Add optional per-band loss reweighting (mean / per_sample modes)

- **Full hash:** `281bfc7c3b7002ef49ad46cbd32b0aca5e268a6b`
- **Date:** 2026-07-17
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A20](RESEARCH_HISTORY.md#a20) (Per-band loss reweighting)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Ratio-preserved targets made MSE amplitude²-weighted, letting red bands
dominate the gradient and degrading shape learning (val W1 1.49 → 2.17 d).
New --band_weight flag rebalances band gradients without touching targets:

- mean: fixed w_b = (S̄_u/S̄_b)² from training-set mean band sums
- per_sample: w_bn = (S_u/max(S_b, clamp·S_u))² from each sample's true
  target, clamp via --band_weight_clamp (default 0.3)

Weights derive only from y (never ŷ) so the amplitude-learning signal is
preserved; applied to mse/wmse/tv/curv terms at all scales, moment loss
untouched. Default none is bit-identical to previous behavior (verified),
smoke tests pass for all three modes.
```

<a id="c-e87f6aa"></a>
### `e87f6aa` — Default --band_weight to per_sample

- **Full hash:** `e87f6aa566444aaa8ea6cd85b98511afdd6cca82`
- **Date:** 2026-07-18
- **Co-authored by:** Claude Opus 4.8
- **Cited in:** [A20](RESEARCH_HISTORY.md#a20) (Per-band loss reweighting)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Alpine A/B on the 50k DDF 10yr set (jobs 30086952 vs 29944893), identical
config apart from the flag:

  none        val W1 2.171 d   per-band <tau> MAE 0.76-2.26 d, r 0.934-0.954
  per_sample  val W1 1.572 d   per-band <tau> MAE 0.58-1.63 d, r 0.960-0.972

That restores the shape fidelity the pre-normalization-fix models had
(val W1 1.49-1.60) while still carrying the inter-band amplitude ratios,
and the MAE gain is uniform across all six bands (22-28%). Fixed `mean`
weights were also tried (job 30086194) and plateaued around 2.0-2.2 d
before hitting walltime at epoch 96 -- a single global weight vector does
not capture the per-sample spread in band amplitude ratios, so it mostly
adds gradient noise. Left available as an option.

Also fix the prior-config merge: it only honoured a saved band_weight_mode
when the key was present, so resuming a run from a config predating this
feature would silently inherit the new per_sample default and train under
a different loss than the original. Such configs now resolve to "none".
```

<a id="c-7183e07"></a>
### `7183e07` — Add AD-targeted loss terms, continuous chromatic amplitude scaling, and subset analysis tool

- **Full hash:** `7183e0730c336860ebe6208c96467e640524fc11`
- **Date:** 2026-07-18
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A21](RESEARCH_HISTORY.md#a21) (AD-targeted losses and continuous amplitude prior)
- **Files changed (8; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), A `PLAN_GENERATIVE_FLOW_HEAD.md`, A [`PLAN_LOSS_AND_DATA_IMPROVEMENTS.md`](originals/PLAN_LOSS_AND_DATA_IMPROVEMENTS.md), M `PROJECT_STATE.md`, A `analyze_per_subset.py`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Implements PLAN_LOSS_AND_DATA_IMPROVEMENTS.md Parts 1-6 (motivated by vb-run
per-subset analysis: AD W1 1.90d vs ~1.25d for analytic families, tail
misallocation, 1% neg-lag leakage, bimodal y/u amplitude prior):

- New optional loss terms in DCNN.jl, threaded through both trainers and
  mirrored in smoke_test_rubin.jl (all default 0 = bit-identical prior
  behavior, verified): --w1_weight (differentiable per-TF W1 on primary
  output), --logtail_weight/--logtail_eps (log-domain tail term),
  --neg_penalty_weight (y-gated negative-lag mass penalty).
- generate_toy_data.jl: decouple simple-shape band AREA scaling from the
  lambda^(4/3) DELAY stretch. Per-sample area exponent beta ~ U(--amp_beta_min,
  --amp_beta_max), default -0.4..4/3, drawn from a side RNG keyed on
  (seed, sample_idx) so RNG streams (and thus lightcurves) are unchanged;
  stored as chromatic_amp_beta metadata (NaN for AD). Lightcurves proven
  invariant (per-band kernel normalization); legacy behavior exactly
  reproducible with beta pinned to 4/3.
- analyze_per_subset.py: per-family/band W1, matched-delay bins, tail-mass
  allocation, neg-lag leakage, amplitude-ratio recovery, AD attribute splits;
  reproduces the vb reference table exactly; caches the Julia test-split map.
- smoke_test_rubin.jl now passes nT_neg to its loss/train calls (was silently
  0), plus PLAN_GENERATIVE_FLOW_HEAD.md (deferred flow-head plan) and
  PROJECT_STATE.md status update.
```

<a id="c-5282284"></a>
### `5282284` — Default the AD-targeted loss terms on (w1=0.2, logtail=0.1, negpen=1.0)

- **Full hash:** `52822843ac0ca1c9f6ab4d93c21942a9e7ac07c9`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A21](RESEARCH_HISTORY.md#a21) (AD-targeted losses and continuous amplitude prior)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
vc/vc_ctrl A/B on the 50k DDF 10yr va dataset (identical configs apart from
the weights) showed the terms cut val W1 1.527 -> 1.398 and AD-subset W1
1.831 -> 1.597, fixed AD y-band tail allocation ([40,80) pred 0.141 -> 0.098
vs true 0.099; [80,200) 3.4x recovery), and cut negative-lag leakage 11x
(0.94% -> 0.09%) with no gaussian/exponential regression. Same promotion
precedent as band_weight per_sample.

Resume path falls back to 0 (not the new defaults) for configs predating the
terms, since those provably trained with them off.
```

<a id="c-ff9595b"></a>
### `ff9595b` — Add flow-head core and conditioning cache (Plan 2 Parts A+B)

- **Full hash:** `ff9595b248500a3b31457bb3bee40b584b5d8d86`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (3; A added, M modified, D deleted, R renamed):** A `cache_flow_conditioning.jl`, A `flow_head.jl`, A `test_flow_head.jl`

```text
Part A: cache_flow_conditioning.jl — one-shot frozen-backbone cache
(det TF predictions + mean/std-pooled encoder context) reproducing the
backbone's exact train/test split from training_config.jld2. Run on the
vc backbone + va dataset: 50k samples, CA.2 parity vs
ensemble_predictions.jld2 median ~1e-9 (max 0.04 from cross-process
cuBLAS nondeterminism in the attention decoder; CPU is bit-identical).

Part B: flow_head.jl — RealNVP-style conditional flow over the
(460,6) TF grid: 10 affine couplings with interleaved tau-parity masks,
zero-init final convs (identity at init), tanh log-scale clamp 2.5, no
BatchNorm; log/standardize target transform with x-space dequantization
for the ~80% zero bins. test_flow_head.jl: CB.1-CB.6 all pass
(round-trip 9.5e-7, logdet vs autodiff Jacobian 9.5e-7, 100-sample
overfit NLL strictly decreasing, CPU/GPU parity, nonzero GPU gradient).
```

<a id="c-345d8b2"></a>
### `345d8b2` — Add flow-head training (Plan 2 Part C); standardized-space dequantization

- **Full hash:** `345d8b2d32ac95a6000f128fb36b217bea1e79c5`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M `flow_head.jl`, M `test_flow_head.jl`, A `train_flow_head.jl`

```text
Dead-bin pre-check on the real cache: 912/2760 (33%) of (bin,band)
entries are constant-zero across all 40k training samples -- almost all
in the far positive-lag tail (tau > 120 d), not the negative-lag region
as hypothesized. Dequantization noise therefore moves from x-space to
standardized x-hat space (equivalent to per-bin noise of sigma_bin*
noise_sigma, which shrinks automatically on dead bins instead of
inflating ~10x through the floored sigma). All CB.1-CB.6 tests re-pass.

train_flow_head.jl: NLL training on the Part A cache (90/10 split of
the 40k train columns; 10k test block untouched for Part D). Run on
GPU: early-stopped at epoch 58/78, val NLL -3.044 nats/bin, train/val
gap -0.0006 (no overfit), 29 min total. CC.1 pass (4.32 nats/bin over
identity init), CC.2 pass (conditioning zeroed costs 3.48 nats/bin).
Artifacts in <model_dir>/flow_head_v1/.

Known issue (diagnosed, fix in next commit): inverse-pass tail blowup
on sampling -- 4.1% of draws contain non-finite bins, 18.4% contain
physically absurd ones, driven by high-sigma_bin bins near tau=0
through exp(s)-stacking plus the final decode exp; dead bins are
structurally immune (0/921 culprits).
```

<a id="c-13742dc"></a>
### `13742dc` — Stabilize flow sampling: training-envelope clamp + s_max=1.5 (adopt v2)

- **Full hash:** `13742dcaaea10eb32dfc8d419bd3046b87d515e0`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M `flow_head.jl`, M `test_flow_head.jl`, M `train_flow_head.jl`

```text
Root-cause A/B of the inverse-pass tail blowup (50 val objects x 100
draws per combo, same seed across legs):

  combo                     non-finite   |y|>1000   draws clamped
  v1 (s_max=2.5) no clamp      4.24%      18.1%        --
  v1 (s_max=2.5) clamp         0%          3.2%       48.2%
  v2 (s_max=1.5) no clamp      0.32%       7.3%        --
  v2 (s_max=1.5) clamp         0%          0.48%      17.4%

v2 also trains BETTER: val NLL -3.279 vs v1's -3.044 (epoch-173
checkpoint of a run killed by a 1h shell cap; finalized via new
--finalize_from path with converged=false provenance). Adopted: v2 with
the envelope clamp always on at sampling time.

The clamp clips post-flow x-hat to the per-bin [min,max] the 36k-sample
flow-train split spans (+/-0.5 margin) before the decode exp -- an
honest prior-support bound, deliberately NOT temperature sampling or
z-clipping, which would distort the base distribution Part D's SBC
calibration is meant to test. Sampling-only: never in the NLL path.
New CB.7 unit test covers clamp counts, clamp-off equivalence, and
no-op margins; full suite passes on CPU and GPU.
```

<a id="c-2bbe635"></a>
### `2bbe635` — Add flow posterior sampling + SBC calibration harness (Plan 2 Part D)

- **Full hash:** `2bbe6359fbb2c2db93452a16fc9ec6fbe557367a`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (2; A added, M modified, D deleted, R renamed):** A `eval_flow_calibration.jl`, A `sample_flow_head.jl`

```text
sample_flow_head.jl: full 10k-test-block posterior sampling (200
clamped draws/object, sharded --start_row/--end_row legs, ~12 min
total on GPU), ensemble_predictions-superset output schema + raw
per-draw scalar functionals. Clamp instrumentation aggregate: 0.048%
of entries, 18.0% of draws touched. Fixed a real leak: GC.gc(false)
never frees per-chunk CuArrays (memory grew 492MiB->4.9GiB/1k objects);
GC.gc(true) per chunk keeps it flat.

eval_flow_calibration.jl: SBC rank histograms (6 band mean delays +
y/u mass ratio), coverage vs nominal, width-vs-|error| reliability,
honesty strata (family/BLR/driving_std_mag/beta quartiles).

First verdict on flow_head_v2 (unconverged, epoch 173): FAIL on
calibration gates. SBC strongly U-shaped all 7 functionals (chi2
3100-7500), cov68 0.44-0.51, cov95 0.71-0.82 -> overconfident.
Point-estimate guard: posterior mean W1 1.791 (+28%, Jensen-biased in
log space); median 1.488 (+6%, AD +3%). Honesty direction correct for
AD and low-driving strata, wrong for BLR. AD y/u ratio width 0.34 vs
true spread 0.37 (good); gauss/exp ratio widths inflated by near-zero
u-mass draws. Next: converge the flow (v2 stopped mid-improvement),
then re-run this harness.
```

<a id="c-a5bbbcc"></a>
### `a5bbbcc` — Add --resume_from/--epoch_offset to flow training; v3 convergence result

- **Full hash:** `a5bbbccab790a33d523f7e0537a88c86a6a93f91`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M `train_flow_head.jl`

```text
Resumed v2 (killed at epoch 173) to true convergence: early stop at
global epoch 234, val NLL -3.2941 vs parent -3.2790 (+0.46% relative,
plateaued). Part D re-run on v3: calibration essentially UNCHANGED --
SBC still U-shaped on all 7 functionals (chi2 4500-7200, band ratio
slightly worse), cov68 0.45-0.51 vs nominal 0.68, W1 mean 1.756/+26%
(median 1.478/+5.7%), BLR honesty direction still wrong. Conclusion:
overconfidence is structural, not an undertraining artifact. Adam
moments are not checkpointed across resume legs (documented in
provenance).
```

<a id="c-f67ee9b"></a>
### `f67ee9b` — Add dilated couplings (v4) + zero-snap experiment; both Part D verdicts

- **Full hash:** `f67ee9b73fddf346c7bde96a2557d77cc23b9a15`
- **Date:** 2026-07-19
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (4; A added, M modified, D deleted, R renamed):** M `flow_head.jl`, M `sample_flow_head.jl`, M `test_flow_head.jl`, M `train_flow_head.jl`

```text
Experiment A (zero-snap decode, no retrain): REJECTED. Snapping y<0.005
to exact zero overshoots the zero-fraction (0.81 vs truth 0.60) and is
neutral-to-negative on every calibration metric; raw y/u ratio stats
blow up (more near-zero denominators). --zero_snap flag kept in
sample_flow_head.jl for reference, default off.

Experiment B (v4, 12-layer dilated coupling schedule
[1,1,2,4,8,16,32,64,128,1,1,1], full-grid receptive field 4*259=1036
bins): moved SBC but band-dependently. u/g materially better (chi2 down
1.5-2.4x, cov68 +4-8pts; bandratio_yu cov68 0.508->0.618, best seen);
r/i/z/y worse, monotonically toward y (chi2 y 7230->18948). MEAN W1
improved strongly (ALL +25.6%->+13.8%, AD +39.2%->+16.0%); MEDIAN AD
gate regressed to FAIL. v4 unconverged (killed at epoch 120, val NLL
-3.227 vs v3's converged -3.294) -- convergence leg needed to separate
"needs training" from "structural cost of long dilations".

Dilation stored in Conv layers' own field, so Flux.state stays
byte-identical for dilation=1 and all v1-v3 artifacts still load
(an initial struct-field approach broke loadmodel! and was fixed).
New CB.8a-c tests (dilated invertibility/logdet/back-compat); full
suite passes.
```

<a id="c-2417e4e"></a>
### `2417e4e` — Add flow-head experiment status doc; pause architecture search

- **Full hash:** `2417e4eec6e4f0b19ff266a1ec2eec9f95907e4d`
- **Date:** 2026-07-20
- **Co-authored by:** Claude Fable 5
- **Cited in:** [A22](RESEARCH_HISTORY.md#a22) (Conditional flow head for uncertainty)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A `FLOW_HEAD_EXPERIMENT_STATUS.md`

```text
Consolidates the v1-v5 iteration ladder (Parts A-D, envelope clamp,
dilated couplings) into a single reviewable status doc. No config
meets the plan's nominal-SBC-coverage pass bar; v3/v4/v5 represent a
genuine three-way tradeoff (safety vs raw fit vs point-estimate +
ratio-calibration wins with real costs). Paused pending a decision on
which direction to take next -- see doc section 6.
```

<a id="c-1d59ac5"></a>
### `1d59ac5` — Fix inter-band response amplitudes

- **Full hash:** `1d59ac515b27c14f0946c0195413e89a18f45634`
- **Date:** 2026-07-21
- **Co-authored by:** no trailer
- **Cited in:** [A23](RESEARCH_HISTORY.md#a23) (Fractional-flux forward response with preserved amplitudes)
- **Files changed (28; A added, M modified, D deleted, R renamed):** M [`ADtransfer.jl`](../../src/ad/ADtransfer.jl), A [`FIX_AMPLITUDE_PLAN.md`](originals/FIX_AMPLITUDE_PLAN.md), M `PLAN_GENERATIVE_FLOW_HEAD.md`, M [`PLAN_LOSS_AND_DATA_IMPROVEMENTS.md`](originals/PLAN_LOSS_AND_DATA_IMPROVEMENTS.md), M `PROJECT_STATE.md`, M [`RUBIN_CRITICAL_NORMALIZATION_FIX.md`](originals/RUBIN_CRITICAL_NORMALIZATION_FIX.md), M [`RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md`](originals/RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md), M [`challenge/ADtransfer.jl`](../../src/ad/ADtransfer.jl), M `challenge/CLAUDE.md`, M `challenge/check_tf_normalization.jl`, M `challenge/generate_crossed_pools.jl`, M `challenge/generate_rubin_observations.jl`, M `challenge/generate_test_data.jl`, M `challenge/generate_training_data.jl`, M [`challenge/merge_rubin_jld2.jl`](../../mock_data_generation/ad/merge_rubin_jld2.jl), M `challenge/plot_rubin_sample.py`, M `challenge/test_training_generation.jl`, A [`forward_response.jl`](../../src/shared/forward_response.jl), M `generate_rubin_observations.jl`, M `generate_test_data.jl`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M `generate_training_data.jl`, M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), M `plot_rubin_sample.py`, M [`run_generate_profile_datasets.sh`](../../mock_data_generation/ad/run_generate_profile_datasets.sh), M `smoke_test_rubin.jl`, A `test_forward_response.jl`, M `test_training_generation.jl`

<a id="c-c2dc55c"></a>
### `c2dc55c` — Recentre chromatic amplitude prior and recalibrate variability scales

- **Full hash:** `c2dc55c560f024a123634acde15848332209849d`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A24](RESEARCH_HISTORY.md#a24) (Recentred amplitude prior and recalibrated variability)
- **Files changed (7; A added, M modified, D deleted, R renamed):** M [`FIX_AMPLITUDE_PLAN.md`](originals/FIX_AMPLITUDE_PLAN.md), A `calibrate_variability_scale.jl`, A `diagnostic_amplitude.jl`, A `diagnostic_compare_runs.jl`, A `diagnostic_snr_compare.jl`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M [`run_generate_profile_datasets.sh`](../../mock_data_generation/ad/run_generate_profile_datasets.sh)

```text
The first amplitude-fixed run showed the inter-band area ratios are now
recoverable (r = 0.82-0.89, fitted beta r = 0.91), but two data-side
calibration errors were found while diagnosing its ~1 day W1 regression.

1. The toy-shape chromatic AREA exponent ran the wrong way. beta was drawn
   from Uniform(-0.4, 4/3), mean +0.467, so the gaussian/exponential half of
   the dataset got MORE variable toward the red (sigma_excess y/u 1.57) while
   the AD physics (0.89) and the data-challenge sample (0.83) get LESS
   variable. The upper edge of 4/3 was the lambda^(4/3) *delay* exponent
   reused as an *amplitude* exponent. beta is now Uniform(-1.13, 0.61), mean
   -0.26 — width unchanged, since that spread is the amplitude signal the
   network learns. Measured mixture tilt after the change: 0.81 (DDF),
   0.80 (WFD), against targets 0.833 / 0.838.

2. variability_scale 0.35 undershot the targets. It came from a 100-sample
   pilot; at that size the AD pool is unrepresentative and the kappa median
   lands at 0.888 instead of 1.0, biasing sigma_excess ~12% low. Measured on
   the 10-year baseline the 50k DDF dataset sits at 0.63-0.91x target.
   Recalibrated against PROFILE_SIGMA_EXCESS_TARGETS on merged multi-shard
   10-year smoke sets: DDF 0.53, WFD 0.51. Worst-band deviation 8.5% (DDF,
   n=800) and 3.8% (WFD, n=600); positivity limiter <= 0.5%, backoff 0%.

Order matters: the beta prior sets the band areas that drive sigma_excess, so
the scale must be calibrated after any change to it.

run_generate_profile_datasets.sh no longer hardcodes 0.35 — VARIABILITY_SCALE
defaults to empty and defers to the per-profile calibrated value. The dead
auto/pilot aliases now error instead of silently selecting the stale number.

Adds the tooling used: calibrate_variability_scale.jl (solves for the scale
that reproduces the targets), diagnostic_snr_compare.jl (per-band variability
vs noise between datasets), diagnostic_amplitude.jl (area-ratio recovery,
which W1 is blind to), diagnostic_compare_runs.jl (scale-free shape errors).

Note the targets themselves come from the data challenge's own simulated
sample lightcurves (challenge/data/*/[WD]*_10year), not observed AGN;
recomputing them from that directory reproduces the hardcoded vectors to
0.994-0.998.
```

<a id="c-9698ef4"></a>
### `9698ef4` — Add golden-reference harness for the PythonCall migration

- **Full hash:** `9698ef4ab7c78edd4c05b333e4eb3f2cde224df5`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (3; A added, M modified, D deleted, R renamed):** A [`.gitignore`](../../.gitignore), A `test/compare_golden.jl`, A [`test/golden/README.md`](originals/test/golden/README.md)

```text
Captures the pre-migration (PyCall) baseline so the PyCall -> PythonCall swap can
be held to bit-identical output rather than eyeballed. The repo has no golden,
regression, or determinism test of any kind today, and nothing at all covering the
Julia<->Python boundary, so this is built before touching the boundary.

test/compare_golden.jl compares two generated datasets field by field. It depends
only on JLD2/Statistics/Printf and deliberately references neither PyCall nor
PythonCall, so the identical script runs before and after the migration.

Comparison is bit-identical by default: elementwise isequal, so NaN matches NaN
and -0.0 vs 0.0 is caught, plus a size check and an explicit type check (a value
returning as Int32 instead of Int64 is a real migration bug and must not pass).
--rtol only adds diagnostics for localising a divergence; it never accepts one.

Fields are split into group A (Python-derived, ^rubin_) and group B (pure Julia).
That split is the diagnostic: A diverging alone means a boundary conversion bug,
whereas B diverging means the Julia RNG draw order changed — a rand() added or
removed, or the mean-mag feasibility backoff loop iterating a different number of
times. The keyed side RNGs (MersenneTwister(hash((seed, sample_idx, :amp_beta)))
and :response_kappa) are order-independent by construction and act as a control.

Bit-identity is the right bar because challenge/lsst_pipeline.py is unchanged and
all three of its RNG streams (eztao addNoise per band, numpy PCG64 in
build_dense_lsst_cadence, JAX PRNG in drw_conditional_sample) are seeded from
Julia integers drawn in a fixed order.

Self-check on R1: 1952 group-A + 838 group-B fields and 49 metadata keys compared,
all matched, exit 0.

test/golden/README.md records the three reference runs, their seeds, the capture
commit and SHA256s. The ~51 MB of .jld2 artefacts are kept outside the repo and
gitignored.
```

<a id="c-4d6ecc3"></a>
### `4d6ecc3` — Add PythonCall and a Julia<->Python boundary test

- **Full hash:** `4d6ecc34207626b746a5de055c1e4869eeb9eae0`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`Manifest.toml`](../../Manifest.toml), M [`Project.toml`](../../Project.toml), A `test_python_boundary.jl`

```text
Installs PythonCall alongside PyCall (both present for now, so each subsequent
migration commit stays independently revertible without a Pkg operation) and adds
the boundary test the repo has never had.

The two must never be loaded in the same process — that would link two libpythons.
They are not: generate_toy_data.jl does not include load_rubin_data.jl, and the six
transitive loaders only reach PyCall via load_rubin_data.jl. For this window
PythonCall is bound to the same interpreter PyCall already uses, via
  JULIA_CONDAPKG_BACKEND=Null
  JULIA_PYTHONCALL_EXE=~/anaconda3/bin/python3
so the binding swap is tested at fixed Python 3.12.7. Pinning Python to 3.11 is a
separate, later commit — conflating the two would make any output diff
uninterpretable.

test_python_boundary.jl, 166 assertions, all passing:

- Conversion semantics, no data files needed. The critical gate is that numpy sees
  a Julia (5,3) Matrix{Float64} as shape (5,3) F-contiguous, NOT transposed, with
  a[0,1] == A[1,2]. This was measured, not assumed: an earlier premise that
  PythonCall might reorient arrays differently from PyCall was wrong, and had it
  been right every downstream number would have been silently corrupted, since
  challenge/lsst_pipeline.py indexes lc_dense_bands[idx, band_i] with band on
  axis 2. Also pins the pydict policy (bare Py(::Dict) gives a juliacall.DictValue
  wrapper, but the Python side indexes mean_mags with str keys) and documents the
  N==6 transpose ambiguity at challenge/lsst_pipeline.py:363 as an assertion.

- Module resolution. Asserts lsst_pipeline.__file__ is the challenge/ copy. This
  closes a live sys.path shadowing hazard: an embedded CPython puts cwd on
  sys.path, and the repo root currently holds a 137-line lsst_pipeline.py stub
  that lacks apply_lsst_pipeline_from_spec, build_dense_lsst_cadence and
  get_valid_loc_idxs. Idempotency of the sys.path insert is asserted too.

- lsst_pipeline surface, deterministic analytic input, no RNG. Covers
  get_valid_loc_idxs, get_median_m5 (asserting `isa Dict`, the regression test for
  the median_m5::Union{Nothing,Dict} annotation in
  challenge/generate_rubin_observations.jl:88), get_loc_mask_coverages,
  apply_lsst_pipeline shape/finiteness/n_obs consistency, and the eztao per-band
  seeding contract (same noise_seed gives bit-identical mag; seed+1 changes mag
  while leaving t and mag_clean identical). build_dense_lsst_cadence is held as a
  Py and fed straight into apply_lsst_pipeline_from_spec — the only automated
  coverage of that design decision.

- drw_conditional_sample, gated on jax being importable.

Data-dependent testsets skip cleanly on a fresh clone; none skipped here.
```

<a id="c-fdef17b"></a>
### `fdef17b` — Migrate generate_toy_data.jl to PythonCall

- **Full hash:** `fdef17b6648431eb2e23f5291f42d2ce210428ee`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl)

```text
This is the file that segfaults. The boundary is now explicit: a value from Python
is a Py until pyconvert'ed, converted once into a concrete Julia type. The policy
is recorded as a comment block at the top of the file.

- 35 pyconvert sites replace PyCall's implicit dict/ndarray auto-conversion.
- mean_mags is wrapped in pydict at all three call sites. Bare Py(::Dict) yields a
  juliacall.DictValue wrapper, and challenge/lsst_pipeline.py indexes mean_mags
  with Python str keys.
- loc_idxs / donor_loc_idxs are wrapped in pylist where Python iterates them.
- The py""" sys.path block is replaced by _ensure_on_syspath (PythonCall has no
  py""" macro), plus a __file__ assertion that lsst_pipeline resolved to the
  challenge/ copy rather than the 137-line root stub.
- cadence_spec is deliberately held as a raw Py and passed straight back into
  Python, rather than round-tripped through a Julia Dict. Python then receives the
  original numpy arrays, and 6 bands x 2 arrays are not rebuilt on each of up to
  13 calls per sample via the mean-mag backoff loop.

One site would have been missed by grepping for `convert(`: line 423 was
`return Float64.(py_result)`, a broadcast rather than a convert call. Under
PythonCall that does not do the right thing.

rand/randn call count is unchanged at 52, so the sequential MersenneTwister draw
order is preserved. valid_loc_idxs and donor_loc_idxs order is untouched, since
challenge/lsst_pipeline.py:194-195 shuffles donor_pool in the order it receives.

## Equivalence

Bit-identical on all three reference configurations (DDF, WFD, and DDF with
--dense_obs_frac 1.0, the last covering the raw-Py cadence_spec path):
group A 1952/1952 matched, group B 756/756, metadata 49/49, VERDICT PASS.

These were run with --blr_fraction 0.0, because the BLR path is NOT reproducible
under the pre-existing code and so cannot serve as a gate for anything.
challenge/ADtransfer.jl:781 generate_random_BLR_params takes no rng argument and
draws all 20 of its parameters from the global task-local RNG, which is never
seeded anywhere in the generator. Two back-to-back runs at the same seed therefore
diverge, starting at the first BLR sample, on HEAD as much as on this branch.
Verified by construction (no Random.seed! anywhere in generate_toy_data.jl or
challenge/ADtransfer.jl) and by control: at --blr_fraction 0.0 HEAD is perfectly
reproducible, and on BLR-on runs PyCall-vs-PyCall diverges by the same amount as
PyCall-vs-PythonCall. The migration adds no divergence.

That bug is pre-existing, out of scope here, and reported separately — it means
same-seed regeneration does not reproduce BLR samples, which contradicts the
RESUME=1 guarantee in run_generate_profile_datasets.sh.
```

<a id="c-6c4fce2"></a>
### `6c4fce2` — Migrate challenge/generate_rubin_observations.jl to PythonCall and fix median_m5 typing

- **Full hash:** `6c4fce2ae07049f2ee740568adab42f014219181`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M `challenge/generate_rubin_observations.jl`

```text
Four Python call sites migrated, plus a latent type bug that PyCall was papering
over.

get_median_m5 returns a Python dict. At lines 294 and 635 the result was passed
straight into sample_source_brightness, whose median_m5::Union{Nothing, Dict}
annotation was satisfied only because PyCall implicitly converted the dict to a
Julia Dict. Under PythonCall it would arrive as a Py and fail the annotation. Fixed
at the boundary rather than by loosening the annotation: both sites now
pyconvert(Dict{String,Float64}, ...), the annotation is tightened to
Union{Nothing, Dict{String,Float64}}, and the now-redundant Float64(...) wrapper
at line 127 is dropped. Boundary conversion and type contract change together so
they cannot drift.

Worth noting the failure mode was safe either way: Py is not <: Dict, so the
un-converted version would have raised a MethodError immediately rather than
silently computing something wrong.

mean_mags is wrapped in pydict at the apply_lsst_pipeline call. The py""" sys.path
block becomes _ensure_on_syspath plus a __file__ assertion. The thread-safety
comments are reworded rather than removed — the GIL is still the GIL, so "not
thread-safe within one process" remains true under PythonCall.

The convert(...) calls at lines 606-608 and 694 read JLD2 (tf_data["τ_tf"],
["Ψ_AD"], ["Ψ_response"], ["Ψ_contaminated"]) and are left as plain convert.

Verified: parses; load_lsst_module's cadence pre-warm and __file__ assertion both
fire cleanly; get_median_m5 returns a real Dict{String,Float64} with the six band
keys and the tightened annotation accepts it (m0=19.615).
```

<a id="c-30ab215"></a>
### `30ab215` — Migrate load_rubin_data.jl to PythonCall

- **Full hash:** `30ab2152ff8c4c4dfa3152dba8c96f7b1ba6305e`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl)

```text
One Python call site: drw_conditional_sample in the DRW gap-fill path, now
pyconvert'ed at the boundary. The py""" sys.path block becomes _ensure_on_syspath
plus a __file__ assertion that lsst_pipeline resolved to the challenge/ copy.

The module-level Ref{Any} cache is kept rather than switched to pynew()/pycopy!().
That idiom exists to make a module-level Py safe across precompilation, and this
file is include'd rather than precompiled, so it buys nothing here. A comment
records that it becomes mandatory if this ever becomes a real package module — a
Py captured at precompile time is a dangling pointer at load time.

The eight convert(...) calls in loadRubinData at lines 304/308/310/347/368/401-403
read JLD2/HDF5, not Python, and are deliberately left as plain convert. Verified
individually: each indexes an f["..."] handle.

Note this path is deprecated in practice — production runs with --no_drw and an
HDF5 cache — but it is kept working.

Verified: parses; boundary test still 166/166; all six transitive loaders
(train_rubin.jl, smoke_test_rubin.jl, diagnostic_toy.jl, diagnostic_plots.jl,
run_diagnostics.jl, challenge/plot_cache_diagnostics.jl) get past their
include("load_rubin_data.jl") with no symbol clash from PythonCall's exports;
drw_conditional_sample returns a finite 201-element Vector{Float64} via pyconvert.

smoke_test_rubin.jl fails on an unrelated pre-existing assertion — its default
dataset challenge/test_rubin_100.jld2 dates from 2026-07-11 and so lacks
metadata/forward_response_model, which the amplitude fix (2026-07-21) made
mandatory at smoke_test_rubin.jl:96. That fails on main too.
```

<a id="c-5bdc28a"></a>
### `5bdc28a` — Remove the stale root generate_rubin_observations.jl and lsst_pipeline.py

- **Full hash:** `5bdc28ab87c30d4e06f38d9da88b32c40fd59439`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (2; A added, M modified, D deleted, R renamed):** D `generate_rubin_observations.jl`, D `lsst_pipeline.py`

```text
Both are superseded by the challenge/ copies and neither can run: the root
script's CADENCE_PATH points at ./fromWeixiang, but that directory now lives under
challenge/, so the parquet it expects is not there.

The root lsst_pipeline.py was also a live sys.path shadowing hazard rather than a
hypothetical one. It is a 137-line subset defining only load_cadence, lsst_sigma,
apply_lsst_pipeline and get_num_locations — it lacks apply_lsst_pipeline_from_spec,
build_dense_lsst_cadence, get_valid_loc_idxs and all the template functions. An
embedded CPython puts the process cwd on sys.path, so `import lsst_pipeline` from
the repo root resolves to this stub unless the challenge/ insert wins. Deleting it
removes the hazard instead of defending against it; the __file__ assertions added
in the migration commits remain as belt-and-braces.

Verified before deleting: challenge/launch_rubin_generation.sh:286,293 invoke
"$SCRIPT_DIR/generate_rubin_observations.jl" with SCRIPT_DIR=challenge/, so they use
the challenge/ copy. No .jl file includes the root one — the only hit,
challenge/generate_crossed_pools.jl:19, is a comment. And after this deletion,
nothing anywhere inserts the repo root on sys.path.

Recoverable with a single git revert if some workflow turns out to depend on them.
```

<a id="c-065da44"></a>
### `065da44` — Remove the PyCall dependency

- **Full hash:** `065da44252f9c4ca77e05edf05fc73b8eaed89bf`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (6; A added, M modified, D deleted, R renamed):** M [`Manifest.toml`](../../Manifest.toml), M [`Project.toml`](../../Project.toml), M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M `smoke_test_rubin.jl`, M `test_python_boundary.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
PyCall is dropped from Project.toml; no .jl file references its API any more. The
two remaining Manifest hits are PythonCall's optional PyCallExt weak-dependency
declaration, not a real dependency.

Also corrects a comment in test_python_boundary.jl that had the central fact
backwards. It claimed PyCall silently transposes a Julia (5,3) Matrix into a (3,5)
C-ordered array while PythonCall does not. Both were probed directly and they are
IDENTICAL: shape preserved at (5,3), F_CONTIGUOUS true, a[0,1] == A[1,2] == 12.0
under each. That mistaken belief was an early premise of this migration, and had it
been true every downstream number would have been silently wrong, since
challenge/lsst_pipeline.py indexes lc_dense_bands[idx, band_i] with band on axis 2.
The assertion is kept as a gate precisely because the consequence would be severe;
the comment now records what was measured rather than what we guessed. The related
note on the N==6 ambiguity is corrected too — that transpose heuristic is dead code
under both bindings, not a PyCall workaround.

Four user-facing strings that still advertised PyCall are updated
(smoke_test_rubin.jl:88,121, generate_toy_data.jl:1888, train_rubin.jl:471).

Verified: all touched files parse; boundary test 166/166.
```

<a id="c-5943441"></a>
### `5943441` — Declare the Python environment via CondaPkg

- **Full hash:** `5943441163a6d401fb1a4f221487cfaa8def9830`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`.gitignore`](../../.gitignore), A [`CondaPkg.toml`](../../CondaPkg.toml), M [`test/golden/README.md`](originals/test/golden/README.md)

```text
Without this file PythonCall provisions its own conda env, and what it provisions
is wrong: a bare run on 2026-07-24 built Python 3.14.6 with none of the packages
challenge/lsst_pipeline.py needs, so the generator would fail at the LSST pipeline
(and it left a .CondaPkg/ directory in the repo, now gitignored). This makes the
environment declared and reproducible instead of accidental — that, rather than the
version pin, is the main reason the file exists.

python is pinned to 3.11 to match Alpine (3.11.14). It is NOT required to fix the
segfault: PythonCall alone was shown to fix that at Python 3.12.7, with 3 of 3
clean n=800 runs against a 6 of 6 PyCall failure baseline. The pin is for
local/Alpine parity and to keep eztao/celerite on a Python they build against.

numpy is held below 2 because celerite compiles against the numpy 1 C API, and
because the major version affects integer promotion and some reduction orderings,
which matters when datasets are compared bit-identically.

eztao and celerite come via pip (eztao is PyPI-only). celerite is declared
explicitly, though eztao depends on it, so a C-extension or numpy-ABI build failure
surfaces at env-build time rather than mid-run. Both built cleanly: eztao 0.5,
celerite 0.4.3 — this was the highest-ranked residual risk in the plan and it did
not materialise.

jax/tinygp/jaxopt are CPU wheels. They are reachable only from
drw_conditional_sample, i.e. the retired DRW gap-fill path; the GPU-heavy script
challenge/preprocess_drw.py runs as a subprocess against whatever python is on
PATH and never uses this env, so CUDA wheels here would cost several GB to
accelerate retired code.

Stage-2 equivalence measured and accepted: output differs from the previous
anaconda 3.12.7 environment by at most 3 ULP (4.4e-16 relative), confined to
rubin_*_err and the mag values derived from them, with every pure-Julia field
bit-identical. Full numbers, cause and rationale in test/golden/README.md.
```

<a id="c-2ba66d7"></a>
### `2ba66d7` — Keep Alpine on its own conda env, and document the PythonCall setup

- **Full hash:** `2ba66d735c8b8a0c835f9220c06bcb87de9f2d3e`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (9; A added, M modified, D deleted, R renamed):** A [`alpine_pythoncall_env.sh`](../../scripts/hpc/alpine_pythoncall_env.sh), M `run_generate_50k.sh`, M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M `run_training.sh`, M `supercomputer_installation.txt`

```text
CondaPkg.toml is right for a laptop checkout but wrong for Alpine: the DCNN2 conda
env there has jax built against the site CUDA modules, and a CondaPkg-built env
would not see them, silently dropping jax to CPU. alpine_pythoncall_env.sh sets
JULIA_CONDAPKG_BACKEND=Null (making CondaPkg.toml inert) and JULIA_PYTHONCALL_EXE
to the interpreter conda just activated.

It is a single sourced file rather than seven copies of two exports, so one SLURM
script cannot silently drift and start building a CondaPkg env on /projects. All
seven scripts that call `conda activate` now source it immediately afterwards:
run_training.sh, run_train.sh, run_train_profile_year.sh, run_generate_50k.sh,
run_generate_ddf_datasets.sh, run_generate_wfd_datasets.sh, run_preprocess_50k.sh.
The shim errors out if no python is on PATH, i.e. if it is sourced before
`conda activate`. All seven pass bash -n.

supercomputer_installation.txt: PyCall references replaced, and a new section
records why the swap happened, the login-node verification to run before submitting
any batch job (including how to spot a .CondaPkg path, which would mean jax lost the
GPU), the Manifest instantiate check under JULIA_DEPOT_PATH=<projects>, and
the two-Python-env footgun on the laptop with CondaPkg.withenv as the fix for
standalone numerical scripts.

Also records that the fix does not depend on staying on Python 3.11 — PythonCall was
shown clean at 3.12.7, the version that crashed PyCall — so an Alpine Python upgrade
is no longer a latent hazard. That was the original concern behind doing this work.
```

<a id="c-fb59363"></a>
### `fb59363` — update shell scripts on supercomputer

- **Full hash:** `fb593630b9902332c14ddcca65929dc69b64de46`
- **Date:** 2026-07-24
- **Co-authored by:** no trailer
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh)

<a id="c-ac0fc1e"></a>
### `ac0fc1e` — Stop the boundary test from segfaulting on Alpine's GPU jax

- **Full hash:** `ac0fc1ef782ab6893506638a04c47f053f6877bc`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M `test_python_boundary.jl`

```text
On Alpine the drw_conditional_sample testset hard-segfaulted the whole process
inside jax's CUDA plugin: CUDABlas::Init -> GemmAutotuner, with XLA warning that
the NVIDIA driver's CUDA 12.8 is older than the PTX compiler's 12.9.86. The
existing try/catch around pyimport("jax") cannot contain that — a segfault kills
the process rather than raising.

The testset now forces JAX_PLATFORMS=cpu before importing jax, and logs the
resolved backend and device list so the choice is visible rather than silent.
Nothing here needs a GPU: the testset only checks drw_conditional_sample's
conversion contract (a Vector{Float64} of the expected length), which the CPU
backend verifies identically. DCNN2_TEST_JAX_GPU=1 opts back into the GPU
backend, which is useful for confirming a driver/toolkit fix.

To be clear about what this is and is not: the GPU/driver mismatch is an Alpine
environment problem, independent of the PyCall -> PythonCall migration. The
production generator never imports jax (only the retired DRW gap-fill path does),
and PyCall would have crashed identically here. This commit stops a verification
harness from taking down the process; it does not paper over a migration defect.

Verified locally: 166/166 still pass, jax backend now reported.
```

<a id="c-7408421"></a>
### `7408421` — Apply the jax CPU guard early enough to actually work

- **Full hash:** `74084217d2a595ef246b82dcf1918aa8b7a9a392`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M `test_python_boundary.jl`

```text
My previous attempt was ineffective and the Alpine log proved it: the guard logged
platforms="cpu" while jax reported devices=[CudaDevice(id=0)], then segfaulted in
CUDABlas::Init exactly as before.

JAX_PLATFORMS is only honoured at jax's FIRST import, and jax is imported much
earlier than the drw_conditional_sample testset. challenge/lsst_pipeline.py:26-33
does `import jax` at module load inside its try/except, so
pyimport("lsst_pipeline") in the module-resolution testset already initializes it.
Setting the variable afterwards does nothing. It is now set at the very top of the
file, before any pyimport.

Added a second line of defence, because the failure mode is a process-killing
segfault that no @test can catch: if the CPU backend was requested but jax still
reports a CUDA device, the testset warns and skips rather than running the
computation. Silence would be indistinguishable from success right up to the crash.

Correcting something I asserted earlier: the production generator DOES transitively
import jax, via lsst_pipeline's module-level guarded import. It never *calls* jax,
which is why generation is unaffected, but "the generator never imports jax" was
wrong.

The underlying Alpine issue is unchanged and unrelated to this repo: jaxlib 0.4.31
linked against cuBLAS 12.9.1.4 and cuDNN 9.19: an ABI skew that segfaults in plain
`python -c "import jax; jnp.ones((512,512)) @ ..."` with no Julia involved.

Verified locally: 166/166, jax now reports [CpuDevice(id=0)].
```

<a id="c-d860445"></a>
### `d860445` — Stop autostop from running out the clock, and add two regularisers

- **Full hash:** `d860445f9ea4259722eaba37af25253ec13a2998`
- **Date:** 2026-07-25
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration); [A27](RESEARCH_HISTORY.md#a27) (Autostop rewrite and regularizers)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
Autostop could never end a run whose metric simply went flat. Two reasons:
patience *doubled* on each LR reduction (15 -> 30 -> 60), so after the second
drop a 100-epoch budget could not reach the threshold; and the trigger compared
the metric against its value `autostopMemory` epochs earlier and fired only if
it had grown *worse*, which a flat curve never does. Runs therefore burned all
100 epochs, dropping the LR at ~45 and ~78 and learning nothing after.

Replace both inline copies with a shared `AutostopState`/`autostop_step!`:
patience counts epochs whose trailing 3-epoch mean validation metric fails to
beat the best so far by `autostop_min_delta` (the mean matters — val W1 wobbles
~1.5% epoch to epoch, so a lone dip would buy a fresh budget). Exhausting it
halves the LR and grants `autostop_extend` more epochs; after `autostop_rounds`
reductions a still-flat curve stops and reverts to the best checkpoint.
Replaying two real members: min_delta 0.001 never stops, 0.01 (the new default)
stops at epoch 79-86 for <=0.7% worse W1, 0.03 stops near 50 for up to 3.6%.

Those runs turn out to be overfitting rather than plateauing — val W1 is flat
from ~45 while train W1 halves to 1.26, a ~1 day gap — so add the two knobs
that attack the gap directly. `augment_input` re-draws Gaussian noise (scaled
per band by that band's own std) and optionally blanks whole bands, on training
batches only, which restores stochasticity to a tensor that is otherwise built
once and replayed identically every epoch. `weight_decay > 0` swaps Adam for
AdamW. Both default to 0.0, reproducing current behaviour exactly, pending an
A/B; both round-trip through training_config.jld2 so a resume cannot silently
drop them.
```

<a id="c-39730b0"></a>
### `39730b0` — Make BLR samples reproducible, and stop storing a mismatched Psi_BLR

- **Full hash:** `39730b0bd96183347fe568d10d29e84891a0ff8e`
- **Date:** 2026-07-24
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A26](RESEARCH_HISTORY.md#a26) (Reproducible BLR-contamination randomness)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`challenge/ADtransfer.jl`](../../src/ad/ADtransfer.jl), M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl)

```text
Two separate bugs, both from unseeded global-RNG use in the BLR path.

## 1. BLR draws came from the global task-local RNG

challenge/ADtransfer.jl generate_random_BLR_params took no rng and drew all 25 of
its values from the global RNG, which is never seeded anywhere in the pipeline.
Separately, generate_BLR_transfer_function's :clouds branch called
BLR.cloudModel without an rng, so the Monte-Carlo cloud gas came from the global
RNG too.

With blr_fraction defaulting to 1/3, a third of every dataset was therefore
unreproducible at a fixed --seed, along with everything downstream: Psi_BLR,
Psi_contaminated, response_min_flux, and the rubin_* magnitudes rendered through
the contaminated response. This also made the RESUME=1 guarantee in
run_generate_profile_datasets.sh ("resumed merge is identical to an uninterrupted
run") false for BLR samples.

Both now take an rng. generate_toy_data.jl supplies keyed side RNGs derived from
(seed, sample_idx) — the convention already used for amp_rng and response_rng —
so the main sequential stream is not perturbed and non-BLR output is unchanged.
BLR_contaminate's 6 randn(rng) chromatic-jitter draws deliberately stay on the
caller's rng for exactly that reason.

cloudModel is given a plain MersenneTwister, not the available :philox path: that
is a different generator and would change the realized gas distribution. The goal
is reproducibility, not a physics change. :disk_wind needed nothing — it has no
random draws.

## 2. The stored Psi_BLR was a different realization than the light curves

generate_toy_data.jl built the BLR kernel twice: once inside BLR_contaminate for
the data, and again afterwards purely to store the Psi_BLR diagnostic. Under the
global RNG those were different cloud realizations, so for every :clouds sample in
every existing dataset the stored Psi_BLR does not correspond to the physics
actually baked into Psi_contaminated and the magnitudes. That is a data-integrity
bug, not just a reproducibility one.

Both sites now derive a fresh MersenneTwister from one shared
blr_kernel_seed = hash((seed, sample_idx, :blr_kernel)), so they are identical by
construction. Comments at both sites say they must stay in sync. BLR_contaminate's
2-tuple return arity is unchanged, so the five other callers keep working
untouched.

## Verification

- BLR runs reproducible: two runs at seed 20260724 with blr_fraction 1/3 are now
  bit-identical (2790 fields, 0 diverged). This previously diverged on Psi_BLR and
  response_min_flux for :clouds samples.
- No collateral damage: at blr_fraction 0.0, output is bit-identical to the
  pre-change tree (2708 fields), confirming the main RNG stream is untouched.
- Stored kernel matches the one used: for a :clouds sample, the kernel recovered
  from BLR_contaminate agrees with a fresh same-seed call to
  generate_BLR_transfer_function (max|delta| 6e-19, blend round-off), and two
  same-seed calls are strictly isequal. Non-vacuous: seed vs seed+1 differ by 4e-4.
- Coverage: the n=32 run has 6 clouds and 5 disk_wind BLR samples; all six clouds
  samples' Psi_BLR are bit-identical across runs.

Note the stale root-level ADtransfer.jl copy still has both bugs. generate_toy_data.jl
includes challenge/ADtransfer.jl, so it is unaffected; the duplicate is left for a
separate cleanup.
```

<a id="c-be82b2f"></a>
### `be82b2f` — Merge migrate-pythoncall: replace PyCall with PythonCall

- **Full hash:** `be82b2f038152c95f117e876916523fb973471e0`
- **Date:** 2026-07-25 · merge commit
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (23; A added, M modified, D deleted, R renamed):** A [`.gitignore`](../../.gitignore), A [`CondaPkg.toml`](../../CondaPkg.toml), M [`Manifest.toml`](../../Manifest.toml), M [`Project.toml`](../../Project.toml), A [`alpine_pythoncall_env.sh`](../../scripts/hpc/alpine_pythoncall_env.sh), M `challenge/generate_rubin_observations.jl`, D `generate_rubin_observations.jl`, M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl), M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), D `lsst_pipeline.py`, M `run_generate_50k.sh`, M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M `run_training.sh`, M `smoke_test_rubin.jl`, M `supercomputer_installation.txt`, A `test/compare_golden.jl`, A [`test/golden/README.md`](originals/test/golden/README.md), A `test_python_boundary.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl)

```text
PyCall's pydecror finalizer calls into CPython from a GC context, and CPython 3.12
moved obmalloc and the GC state per-interpreter, so _PyObject_Free faults. This
made local data generation unusable: ~50% of 200-sample runs and ~100% of
800-sample runs segfaulted. Alpine escaped it only by running Python 3.11.14.

PythonCall guards the decref with PyGILState_Check. Measured at the SAME Python
3.12.7 that was crashing: 3 of 3 clean 800-sample runs against a 6 of 6 PyCall
failure baseline, then 5 of 5 across the full acceptance matrix (3x DDF n=800,
1x WFD n=800, 1x DDF n=200) with peak RSS flat at 2.78-2.86 GB, so no
deferred-decref queue leak. The fix therefore does not depend on staying on 3.11 —
it will hold when Alpine upgrades, which was the original reason for doing this.

Ruled out by direct test before settling on the binding as the cause:
BroadLineRegions, juliacall, the BLR CUDA extension, thread count, Julia 1.12.1 vs
1.12.6, shard size, PYTHONMALLOC=malloc, and GC.enable_finalizers guards.

Equivalence was validated in two stages so the binding swap and the Python
environment change stayed independent variables. Stage 1 (PythonCall at the same
anaconda 3.12.7) is bit-identical to PyCall on all three reference configurations.
Stage 2 (the committed CondaPkg env, Python 3.11.0 / numpy 1.26.4) differs by at
most 3 ULP (4.4e-16 relative), confined to rubin_*_err and the mag values derived
from them, with every pure-Julia field bit-identical — numpy-build sqrt rounding,
accepted deliberately and documented in test/golden/README.md.

Also in this branch:
- The Julia<->Python boundary is now explicitly typed (pyconvert at the boundary,
  pydict/pylist inbound) rather than relying on PyCall's implicit auto-conversion.
- A boundary test that did not previously exist, 166 assertions, plus
  test/compare_golden.jl for bit-identical dataset comparison. The repo had no
  golden, regression, or determinism test of any kind before this.
- CondaPkg.toml declares the Python env. Without it PythonCall silently provisions
  its own — observed building Python 3.14.6 with no eztao, which would fail the
  generator mid-run.
- alpine_pythoncall_env.sh keeps Alpine on its own CUDA-matched conda env; all
  seven run_*.sh scripts source it after their conda activate.
- Deleted the stale root generate_rubin_observations.jl (its CADENCE_PATH pointed
  at a directory that has since moved under challenge/) and the root
  lsst_pipeline.py stub, which was a live sys.path shadowing hazard.
- Fixed median_m5's typing in challenge/generate_rubin_observations.jl, which had
  been relying on PyCall's implicit dict conversion to satisfy a ::Dict annotation.

Validated on Alpine end to end before merging: boundary test, and generation
through run_generate_profile_datasets.sh including merge and both trims.

Merge conflicts with main's autostop work were auto-resolved; verified afterwards
that the shim survived in all seven scripts and still sits after conda activate,
that autostop_min_delta and DCNN.jl are intact, and that a generation smoke run
passes check_tf_normalization.
```

<a id="c-d650108"></a>
### `d650108` — Make the Alpine env shim self-guarding, path-aware, and instantiate the depot

- **Full hash:** `d6501088eaec868aa6bf79114312a6d20e541ffa`
- **Date:** 2026-07-25
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (3; A added, M modified, D deleted, R renamed):** M [`alpine_pythoncall_env.sh`](../../scripts/hpc/alpine_pythoncall_env.sh), M `challenge/launch_rubin_generation.sh`, M [`run_generate_profile_datasets.sh`](../../mock_data_generation/ad/run_generate_profile_datasets.sh)

```text
Three gaps found while answering "is this sourced automatically?" — the honest
answer was "mostly".

1. Coverage. The seven SLURM wrappers source the shim, but
   run_generate_profile_datasets.sh (the inner driver, which forks the shards) and
   challenge/launch_rubin_generation.sh did not. Both can be invoked directly rather
   than through a wrapper, and both fork Julia. They now source it too.

   To make that safe everywhere, the shim is now self-guarding: it returns
   immediately unless /scratch/alpine exists. Off Alpine it must change nothing —
   exporting JULIA_CONDAPKG_BACKEND=Null on a laptop would bypass the CondaPkg
   environment local runs depend on. Verified: sourcing it here leaves both
   JULIA_CONDAPKG_BACKEND and the data paths unset.

2. Data paths. The cadence parquet and template trees live on scratch, not in the
   home checkout, so generate_toy_data.jl's repo-relative defaults do not resolve
   and every interactive run needed four manual exports. The shim now sets them,
   but only when the path exists and is not already set, so a deliberate override
   wins and a missing tree still fails loudly where it is used rather than being
   masked by a bogus path.

   Note the asymmetry, which I initially got wrong: the parquet files are directly
   under $DCNN2_SCRATCH/fromWeixiang with NO challenge/ component, while the
   template trees ARE under $DCNN2_SCRATCH/challenge/data/. Both forms are taken
   from the exports already in run_generate_{ddf,wfd}_datasets.sh rather than
   inferred.

3. Depot instantiate. No script ran Pkg.instantiate, so after a pull that adds a
   package the first generation job would have up to N_SHARDS=64 Julia processes
   installing and precompiling into /projects simultaneously. Julia locks
   precompilation, but 64-way contention on a parallel filesystem is slow and
   flaky. The shim now does it once, serially, and exports DCNN2_PKG_READY=1 so
   forked shards inherit it and skip. It aborts loudly on failure rather than
   letting jobs start against a broken depot.
```

<a id="c-f110855"></a>
### `f110855` — Merge fix-blr-rng: make BLR samples reproducible and Psi_BLR consistent

- **Full hash:** `f110855d0a9b0bd41d1c05557c267609db8511a5`
- **Date:** 2026-07-25 · merge commit
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A26](RESEARCH_HISTORY.md#a26) (Reproducible BLR-contamination randomness)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M [`challenge/ADtransfer.jl`](../../src/ad/ADtransfer.jl), M [`generate_toy_data.jl`](../../mock_data_generation/ad/generate_toy_data.jl)

```text
Two bugs, both from unseeded global-RNG use in the BLR path.

generate_random_BLR_params drew all 25 of its parameters from the global
task-local RNG, and generate_BLR_transfer_function's :clouds branch drew the
Monte-Carlo cloud gas from it too. The global RNG is never seeded anywhere in the
pipeline, so with blr_fraction defaulting to 1/3, a third of every dataset was
unreproducible at a fixed --seed — along with Psi_BLR, Psi_contaminated,
response_min_flux and the rubin_* magnitudes rendered through the contaminated
response. It also made run_generate_profile_datasets.sh's RESUME=1 guarantee
("resumed merge is identical to an uninterrupted run") false for BLR samples.

Separately, and worse: generate_toy_data.jl built the BLR kernel twice — once
inside BLR_contaminate for the light curves, and again afterwards purely to store
the Psi_BLR diagnostic. Under the global RNG those were different cloud
realizations, so in every dataset generated before this commit, every :clouds
sample's stored Psi_BLR does not correspond to the physics actually in
Psi_contaminated and the magnitudes. That is wrong data, not just irreproducible
data. It does not invalidate trained models — Psi_BLR is a diagnostic, and the
training target is pure Psi_AD — but any analysis that read Psi_BLR from a pre-fix
dataset was reading a different realization than the light curves beside it.

Both fixed via keyed side RNGs derived from (seed, sample_idx), the convention
already used for amp_rng and response_rng, so the main sequential stream is
untouched and non-BLR output is unchanged. The two kernel construction sites now
share one blr_kernel_seed and so agree by construction. cloudModel is given a plain
MersenneTwister rather than the available :philox path, which is a different
generator and would have changed the realized gas distribution instead of merely
making it reproducible. :disk_wind needed nothing — it has no random draws.

Verified on the merged tree, not just on the branch: two 12-sample runs at the same
seed with blr_fraction 1/3 are bit-identical (732 Python-derived + 315 pure-Julia
fields, 0 diverged).

The stale root-level ADtransfer.jl copy still carries both bugs. It is unreachable
from generate_toy_data.jl, which includes the challenge/ copy, and is left for a
separate cleanup alongside the other root duplicates.
```

<a id="c-dcd0a80"></a>
### `dcd0a80` — Keep the input augmentation's std on the GPU

- **Full hash:** `dcd0a803e50d6d11191897bfb18e7c5e20adc7e2`
- **Date:** 2026-07-25
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A27](RESEARCH_HISTORY.md#a27) (Autostop rewrite and regularizers)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl)

```text
`augment_input` took `std(lc, dims=1)` of a *view* of the batch. GPUArrays
registers its `Statistics._mean` method for the concrete GPU array type only,
so a `SubArray` wrapper missed it, fell through to the generic reduction, and
died on the `first(A)` that method uses to infer its accumulator type — a
scalar index into a CuArray. CPU runs never noticed; any GPU run with
`--aug_noise_frac > 0` failed immediately.

Reduce by hand instead: `sum` over a wrapped array *does* dispatch to the GPU
mapreduce, so E[x²]−E[x]² keeps the whole thing on-device and still avoids
materialising the slice, which is why it was a view to begin with. That is the
population σ rather than Statistics' ÷(N−1); at nT=3653 the difference is 0.01%
of an already free knob.
```

<a id="c-75df0c4"></a>
### `75df0c4` — Source the env shim from SCRIPT_DIR, not from BASH_SOURCE

- **Full hash:** `75df0c43616c7cfd0bf6319cc967db6b66eab07f`
- **Date:** 2026-07-25
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (7; A added, M modified, D deleted, R renamed):** M `run_generate_50k.sh`, M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`, M `run_preprocess_50k.sh`, M `run_train.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M `run_training.sh`

```text
`sbatch` runs a *copy* of the submitted script out of the node's spool
directory, so `${BASH_SOURCE[0]}` is /var/spool/slurmd/jobNNN/slurm_script and
`dirname` of it points at a directory that holds nothing but that copy — the
source of alpine_pythoncall_env.sh failed with "No such file or directory" the
moment a job actually ran.

Every one of these wrappers already computes `SCRIPT_DIR` at the top, with
exactly the right `${SLURM_SUBMIT_DIR:-...}` fallback for this case, and every
one of them already uses it for `cd` and for the Julia/Python paths further
down. Only the source line was still resolving the path for itself. Use
SCRIPT_DIR there too.

Unchanged: run_generate_profile_datasets.sh and challenge/launch_rubin_generation.sh
are invoked directly rather than through sbatch, so BASH_SOURCE is correct there.
```

<a id="c-8d99993"></a>
### `8d99993` — Set JULIA_DEPOT_PATH in the env shim, before it instantiates

- **Full hash:** `8d99993000ea9c9252247357a8761c92aba773c3`
- **Date:** 2026-07-25
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A25](RESEARCH_HISTORY.md#a25) (PyCall → PythonCall migration)
- **Files changed (7; A added, M modified, D deleted, R renamed):** M [`alpine_pythoncall_env.sh`](../../scripts/hpc/alpine_pythoncall_env.sh), M `run_generate_50k.sh`, M `run_generate_ddf_datasets.sh`, M `run_generate_wfd_datasets.sh`, M `run_train.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M `run_training.sh`

```text
The shim's `Pkg.instantiate(); Pkg.precompile()` ran with no depot configured, so
it installed into the default ~/.julia and hit Alpine's 2 GB home quota — ENOSPC
on the CUDA, HDF5, Qt6 and Xorg artifacts. Every wrapper did export the /projects
depot, but on the line *after* the one that sources this file, which is far too
late: instantiate is the step that actually populates a depot.

Set it here instead, ahead of the instantiate, and drop the now-redundant export
from the wrappers. Prepending rather than replacing keeps writes on /projects
while a caller's existing depot stays readable, and the case guard means sourcing
this twice cannot stack duplicate entries. `DCNN2_JULIA_DEPOT` overrides.

This also fixes the two drivers that source the shim directly rather than through
a SLURM wrapper — run_generate_profile_datasets.sh and
challenge/launch_rubin_generation.sh never set a depot at all.
```

<a id="c-14d2a5b"></a>
### `14d2a5b` — Add DCNN2_BLR planning document for velocity-resolved BLR RM

- **Full hash:** `14d2a5b6d2da15dbdda6354708c0b287cfed1070`
- **Date:** 2026-07-31
- **Co-authored by:** Claude Fable 5
- **Cited in:** [B00](RESEARCH_HISTORY.md#b00) (Initial velocity-resolved BLR plan)
- **Files changed (2; A added, M modified, D deleted, R renamed):** A `DCNN2_BLR/PLAN.md`, A `DCNN2_BLR/README.md`

```text
18-step implementation plan porting DCNN2's architecture and data-pipeline
lessons back to velocity-resolved BLR reverberation mapping: 51-channel
velocity grid, 2D (tau,v) output head, table-driven campaign simulators
(STORM, SAMP, 3C 273 decades) built from real published epoch tables,
crossed-design generation, and the amplitude-preserving normalization law.
Each step is self-contained for independent LLM implementation sessions.
```

<a id="c-2090131"></a>
### `2090131` — Variable-length inputs: continuous span resampling + absence invariant

- **Full hash:** `2090131c35cd12d1377ec4840ae3864af677d1a4`
- **Date:** 2026-08-10
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A28](RESEARCH_HISTORY.md#a28) (Continuous 1–10 yr training data)
- **Files changed (13; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), A `PLAN_VARIABLE_LENGTH_INPUTS.md`, M `calibrate_variability_scale.jl`, M `challenge/calibrate_variability_targets.jl`, M `challenge/compare_training_vs_samples.jl`, A [`challenge/resample_rubin_dataset_lengths.jl`](../../mock_data_generation/ad/resample_rubin_dataset_lengths.jl), M `diagnostic_amplitude.jl`, A `diagnostic_length_bins.jl`, M `diagnostic_snr_compare.jl`, M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl), A [`variable_span_guard.jl`](../../src/ad/variable_span_guard.jl)

```text
Retires the fixed 1yr/3yr/10yr specialist split in favour of one model trained
across a continuum of baselines. The unet_attn* architecture is already
length-agnostic, so this is a data + loader change, not an architecture change
(see PLAN_VARIABLE_LENGTH_INPUTS.md).

New: challenge/resample_rubin_dataset_lengths.jl
  Draws a per-sample observation span from U(1,10) yr, rounded to whole days,
  by trimming a 10yr parent. Unlike trim_rubin_dataset_length.jl it does NOT
  rewrite the root `times` vector or metadata/total_days: per-sample spans
  differ, so the file keeps the parent grid and only observation records are
  truncated. driving_mag is deliberately left untrimmed because the loader
  reconstructs its time axis from the global t_max_days. Adds per-sample
  sample_obs_span_days + parent_sample_id, and metadata/variable_obs_span.

The governing invariant: for a sample with span L, both the lightcurve and the
mask channel are exactly zero past L at every stage. Enforcing it took four
changes, three of which are not where you would first look:

- load_rubin_data.jl: truncate after the gap-fill branch closes, not by
  patching extrapolation_bc. Those Flat() calls are only the linear *fallback*
  paths; the live DRW call hands the whole t_grid to drw_conditional_sample and
  gets a full-length GP realization back, and the cache path skips Julia
  interpolation entirely. Verified: 100% of post-year-1 values are populated on
  the DRW path, so a 1yr sample would otherwise have trained on nine years of
  synthetic lightcurve under a zero mask.
- load_rubin_data.jl: reject a DRW cache whose input_path does not match the
  file being loaded. A parent-built cache has identical sample IDs and grid
  shape, so it passed every existing check while supplying values conditioned
  on post-cutoff observations.
- load_rubin_data.jl: centre the driving target on the observed window. It was
  centred on the full-span mean while inputs use their observed-window mean,
  leaving the auxiliary head an offset fixed entirely by unseen years.
- DCNN.jl augment_input: re-impose absence after adding noise, and size the
  sigma estimate by the present region rather than a flat 1/nT. Absence is
  "value is zero AND no observation", not "mask == 0" — the mask marks visit
  epochs (density ~0.03) and is zero across seasonal gaps where the gap-filled
  curve is legitimately nonzero.

DCNN.jl loss_dual_head: a 2-channel Y_drv carries a validity mask; score the
driving head only where there was input, normalising per sample and then
averaging. Pooling across the batch instead would hand a 10yr sample ~91% of
the driving gradient against a 1yr one.

Guards (variable_span_guard.jl): calibrate_variability_scale.jl,
diagnostic_snr_compare.jl, diagnostic_amplitude.jl,
challenge/compare_training_vs_samples.jl and
challenge/calibrate_variability_targets.jl aggregate statistics that assume a
uniform baseline. On a resampled file metadata/total_years still reads 10, so
those checks pass while sigma_excess / SNR / n_obs quietly become measures of
span. They now refuse unless passed --allow-variable-span.

New: diagnostic_length_bins.jl reports W1 + per-band MAE binned by true span,
with tight anchor windows for the only defensible head-to-head comparisons
against the existing specialists.

All changes are no-ops on fixed-span datasets: Y_drv keeps 1 channel, the
legacy Flux.mse branch is taken, and augment_input reduces to its previous
behaviour.
```

<a id="c-11ea7b9"></a>
### `11ea7b9` — Add run_resample_continuous_datasets.sh Alpine runner

- **Full hash:** `11ea7b9e5f9939a53942346afc9331d4c2f621dc`
- **Date:** 2026-08-10
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A28](RESEARCH_HISTORY.md#a28) (Continuous 1–10 yr training data)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A [`run_resample_continuous_datasets.sh`](../../mock_data_generation/ad/run_resample_continuous_datasets.sh)

```text
Wraps challenge/resample_rubin_dataset_lengths.jl in the same conventions as
run_generate_profile_datasets.sh: profile normalization, scratch paths, tee'd
logs, reuse-unless-FORCE_REGENERATE. Reuses the existing 10yr parents rather
than regenerating.

Refuses N_SIBLINGS > 1 until loadRubinData splits on parent_sample_id — the
split is positional today, so siblings of one object would land on both sides
of train/test and leak the target.
```

<a id="c-2e74bcb"></a>
### `2e74bcb` — Add SLURM wrapper for resampling; teach the trainer the 'cont' span

- **Full hash:** `2e74bcb8d5a6abfc863943f8352d086c3d4151ee`
- **Date:** 2026-08-10
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A28](RESEARCH_HISTORY.md#a28) (Continuous 1–10 yr training data)
- **Files changed (2; A added, M modified, D deleted, R renamed):** A `run_resample_continuous.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh)

```text
run_resample_continuous.sh: CPU-only sbatch wrapper around
run_resample_continuous_datasets.sh, matching run_generate_wfd_datasets.sh's
conventions (conda activate, alpine_pythoncall_env.sh, scratch-rooted log).

run_train_profile_year.sh now accepts 'cont' alongside 1|3|10 rather than
needing a duplicate 230-line script. Introduces SPAN_TAG so the dataset lives
under <PROFILE>/cont/ with a _cont_ suffix instead of <PROFILE>/<N>yr/ and
_<N>yr_; everything else — nT/t_max_days probing, DEFAULT_ARGS, --no_drw, the
GPU sbatch header — is unchanged, which is what keeps the continuous run
comparable to the existing specialists.

Verified the resampler's output path and the trainer's input path agree.
```

<a id="c-ba060a7"></a>
### `ba060a7` — Resampler runners: accept CLI flags, not just env vars

- **Full hash:** `ba060a73f9c62143918328c818f116e65394cb88`
- **Date:** 2026-08-10
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A28](RESEARCH_HISTORY.md#a28) (Continuous 1–10 yr training data)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M `run_resample_continuous.sh`, M [`run_resample_continuous_datasets.sh`](../../mock_data_generation/ad/run_resample_continuous_datasets.sh)

```text
DATA_VERSION and friends were env-only, which silently does the wrong thing
under sbatch: a bare `DATA_VERSION=aug` on its own line is a shell variable,
not an exported one, so the batch job never inherits it and the run falls back
to the default and fails on a nonexistent parent path.

Both runners now take --data_version/--min_years/--max_years/--seed/
--total_samples/--scratch_root/--n_siblings/--force, matching the flag
convention run_train_profile_year.sh already uses. Environment variables still
work as defaults; a flag always wins. The sbatch wrapper captures its arguments
before `set --` clears them and forwards them verbatim.
```

<a id="c-957e090"></a>
### `957e090` — Resampler: attribute empty bands to parent vs trimming

- **Full hash:** `957e090405ca168da9c1f39255d6f4b97310be49`
- **Date:** 2026-08-10
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A28](RESEARCH_HISTORY.md#a28) (Continuous 1–10 yr training data)
- **Files changed (1; A added, M modified, D deleted, R renamed):** M [`challenge/resample_rubin_dataset_lengths.jl`](../../mock_data_generation/ad/resample_rubin_dataset_lengths.jl)

```text
The old message said empty bands were 'expected at short spans in sparse
cadences', which misattributes them. Measured on the va parents: ~86% of
band-slots that are empty after trimming were ALREADY empty in the parent
(concentrated in z/y), and trimming newly empties only ~0.2% of band-slots.
The count also barely varies with span (1.9% at 1-2yr vs 1.0% at 9-10yr),
which is the signature of a pre-existing property rather than a truncation
artifact.

Now reports the total, how many were inherited, and how many trimming actually
created, so the number is interpretable instead of alarming.
```

<a id="c-3d14baa"></a>
### `3d14baa` — Add training-set scaling test (nested subsets, fixed test set)

- **Full hash:** `3d14baade20bb3cf772f02367a29ddb99d6a24f6`
- **Date:** 2026-08-11
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A29](RESEARCH_HISTORY.md#a29) (Training-set scaling test)
- **Files changed (2; A added, M modified, D deleted, R renamed):** A `run_scaling_test.sh`, A `scaling_test_rubin.jl`

```text
Answers whether validation W1 is still falling at the current 50k -- i.e. whether
generating more data is the highest-value spend, or whether the lever is elsewhere
(crossed TF/driving pairing, siblings, or the cadence floor).

scaling_test_rubin.jl loads one dataset ONCE and trains the same model on nested
subsets of the training split. Three things are held fixed so the curve measures data
and nothing else: the test split (never touched), the model init (Random.seed!(7919)
before every point, = production member 1), and every hyperparameter. Subsets are
prefixes of one permutation, so 5000 is a subset of 10000 is a subset of 20000 --
the difference between two points is "the data we added", not "a different draw".

Two reporting traps handled:

- losses[1, epoch+1] in trainModel_dual! is a SUM over batches, so raw train loss
  scales with n_train for purely mechanical reasons. Normalized per batch here.
  Val loss is fine as-is (same fixed test loader every point). W1 is already a
  per-pair mean via evaluate_tf_w1_dual, so it is the metric the curve uses.
- autostop truncates the metric arrays to the best epoch when it fires but leaves
  them full-length when the epoch budget runs out first. The best epoch is located
  explicitly, and a point that exhausts the budget is flagged hit_budget=yes -- it
  is undertrained and is not a valid point on the curve. --epochs defaults to 80
  rather than production's 50 so autostop, not the budget, decides convergence.

Results are rewritten after every point, ascending in size, so a wall-clock timeout
still leaves a usable partial curve.

run_scaling_test.sh writes to <SCRATCH_ROOT>/scaling_test/<PROFILE>_<SPAN>_<VER>_<TAG>/,
deliberately outside the <PROFILE>/<span>/ trees so it cannot collide with a production
model dir or be found by train_rubin.jl --eval_only discovery, and refuses to overwrite
an existing result. Dataset version is a flag, not an env var (sbatch drops unexported
shell variables).

Verified end to end on challenge/smoke_profile_wfd_100.jld2: 3 points, correct subset
nesting, fixed 20-sample test set, budget-hit flagging, slope table, readable JLD2.
```

<a id="c-8ad2527"></a>
### `8ad2527` — Add scaling-law figure for the paper appendix

- **Full hash:** `8ad2527d1bbbc7f7624d0cc454ba82fc574b071b`
- **Date:** 2026-08-12
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A29](RESEARCH_HISTORY.md#a29) (Training-set scaling test)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A `plot_scaling_law.jl`

```text
plot_scaling_law.jl builds a two-panel figure from a scaling_results.jld2:
(a) validation W1 vs N_train with the fitted saturating law, its asymptote and
68% range, and the extrapolation past the largest size trained; (b) the marginal
W1 gain per doubling of N_train, measured and predicted, against the epoch-scatter
noise floor. House style (Times, FS=1.5, LaTeXStrings) matches plot_validation.jl.

The fit is recomputed from the data file rather than hardcoded, so the figure
tracks the underlying run.

Two choices about which number is plotted, both deliberate:

- Points are the MEAN of val W1 over the final 20 epochs, not the `best_val_w1`
  minimum stored by scaling_test_rubin.jl. The curves plateau and then oscillate
  with 2.6-6.6% amplitude, so the minimum is the luckiest draw of a noisy series;
  it is biased low by 3-10%, and worse at small N, which flattens the apparent
  curve. Slopes from the mins read -0.271/-0.235/-0.159/-0.085 versus
  -0.340/-0.261/-0.141/-0.110 from the plateau means.
- Error bars are the standard deviation of that same window, not its standard
  error. The epochs are strongly autocorrelated, so the SEM would understate the
  uncertainty; the asymptote's 68% range widens from [1.84, 1.93] to
  [1.63, 2.03] d under the conservative choice, and the paper claim should use
  the latter.

GR emits Times as a non-embedded PDF base-14 font, which renders fine but is
flagged by AAS/MNRAS submission checks, so the script also writes a
Ghostscript-embedded copy when gs is available (non-fatal if it is not).

Plot outputs are not committed, matching the existing convention that the repo
tracks plotting scripts only.
```

<a id="c-4774418"></a>
### `4774418` — Add cont-vs-specialist head-to-head evaluation

- **Full hash:** `4774418d344b66e9950ab64b1a13e9f8dc24f2d4`
- **Date:** 2026-08-13
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A30](RESEARCH_HISTORY.md#a30) (Continuous-versus-specialist evaluation and legacy-data guard)
- **Files changed (3; A added, M modified, D deleted, R renamed):** A [`challenge/subset_test_split.jl`](../../mock_data_generation/ad/subset_test_split.jl), A `eval_cont_vs_specialist.jl`, A `plot_cont_vs_specialists.jl`

```text
Answers "does the continuous 1-10 yr model beat the length specialist at
that length?" for each of the 1/3/10 yr anchors.

challenge/subset_test_split.jl extracts exactly the models' test split from
a 50k dataset, preserving sample IDs. The split reconstruction is verified
against the `split/test_sample_ids` group stored in training_config.jld2:
the 10000 IDs match in the same order. Loading the 20% subset instead of
the full file drops peak RAM for an nT=3653 evaluation from ~19 GB to
under 2 GB.

eval_cont_vs_specialist.jl runs both models over the identical samples and
reports paired W1 with a bootstrap CI. Three confounds are controlled:
ensemble size is matched to the first N members of the smaller ensemble,
each specialist is fed at its native nT (drv_kernel derives from
inputShape[1], so a checkpoint only reloads at its training length), and
the continuous model is fed a 3653-grid built from the genuinely trimmed
fixed-span files with LC and mask zeroed past the span -- not from
truncating a gap-filled 10 yr curve, which would leak observations across
seasonal gaps.

plot_cont_vs_specialists.jl renders the three-panel figure.
```

<a id="c-37f3334"></a>
### `37f3334` — Add a legacy/corrected discriminator for the chromatic area exponent

- **Full hash:** `37f3334d61c943497eb06ae3763ba1b2e11ceb5a`
- **Date:** 2026-08-13
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A30](RESEARCH_HISTORY.md#a30) (Continuous-versus-specialist evaluation and legacy-data guard)
- **Files changed (1; A added, M modified, D deleted, R renamed):** A `challenge/check_chromatic_amp_beta.jl`

```text
The stored testY inside four Alpine ensemble_predictions.jld2 files carries
band areas that the local datasets do not: for gaussian/exponential TFs the
y/u area ratio is ~3.7x too large, while AD TFs agree. That is the signature
described at generate_toy_data.jl:902 -- the lambda^(4/3) delay exponent
misapplied to the amplitude, i.e. the generator omitting the
`/ scale_factors[b]` division at generate_toy_data.jl:990, so band area
carries the delay stretch on top of the drawn area exponent beta.

Neither check_tf_normalization.jl nor W1 can see this: shapes are identical
band by band, and per-band W1 normalizes each band to unit mass. This script
compares each toy sample's observed y/u area ratio against (lambda_y/lambda_u)^beta
using the sample's own stored chromatic_amp_beta, which separates the two
conventions by a factor of ~3.7.

All seven local `va` datasets pass as CORRECTED, with a median residual of
0.03%.
```

<a id="c-f80c649"></a>
### `f80c649` — Require --data_version instead of silently defaulting to v1

- **Full hash:** `f80c64953bc892b0a0c081062e9b86be6ad96d92`
- **Date:** 2026-08-13
- **Co-authored by:** Claude Opus 5
- **Cited in:** [A30](RESEARCH_HISTORY.md#a30) (Continuous-versus-specialist evaluation and legacy-data guard)
- **Files changed (2; A added, M modified, D deleted, R renamed):** M `run_scaling_test.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh)

```text
Both wrappers fell back to DATA_VERSION=v1, whose gaussian/exponential TF
targets carry the lambda^(4/3) delay stretch on their band amplitudes -- the
legacy bug described at generate_toy_data.jl:902, where the amplitude is not
divided by scale_factors[b] and so tracks the delay exponent rather than the
drawn area exponent beta.

That default is what produced the four fixed-span ensemble_predictions.jld2
files whose stored testY does not match the corrected datasets. The failure
mode is invisible from the outputs: the sample IDs, the train/test split and
every TF shape are correct, and per-band W1 normalizes each band to unit mass
so the headline metric does not move at all. Only per-band MAE and
amplitude-ratio diagnostics are wrong, on the ~50% of samples that are not AD.

Both scripts now exit 2 with a usage message when --data_version is absent.
run_train_profile_year.sh still accepts an explicit JLD2_PATH as the escape
hatch for naming a dataset file directly.

Verified: both exit 2 with no flag, both proceed to the existing "Dataset not
found" check with --data_version va, and both pass bash -n.
```

<a id="c-ad61142"></a>
### `ad61142` — Merge variable-length continuous Rubin pipeline

- **Full hash:** `ad611429d3650077b65db4a88712529a10b047ba`
- **Date:** 2026-08-20 · merge commit
- **Co-authored by:** no trailer
- **Cited in:** [A31](RESEARCH_HISTORY.md#a31) (Branch integration)
- **Files changed (16; A added, M modified, D deleted, R renamed):** M [`DCNN.jl`](../../src/DCNN.jl), A `PLAN_VARIABLE_LENGTH_INPUTS.md`, M `calibrate_variability_scale.jl`, M `challenge/calibrate_variability_targets.jl`, M `challenge/compare_training_vs_samples.jl`, A [`challenge/resample_rubin_dataset_lengths.jl`](../../mock_data_generation/ad/resample_rubin_dataset_lengths.jl), M `diagnostic_amplitude.jl`, A `diagnostic_length_bins.jl`, M `diagnostic_snr_compare.jl`, M [`load_rubin_data.jl`](../../src/ad/load_rubin_data.jl), A `run_resample_continuous.sh`, A [`run_resample_continuous_datasets.sh`](../../mock_data_generation/ad/run_resample_continuous_datasets.sh), M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), M `smoke_test_rubin.jl`, M [`train_rubin.jl`](../../training/ad/train_rubin.jl), A [`variable_span_guard.jl`](../../src/ad/variable_span_guard.jl)

<a id="c-af1e83e"></a>
### `af1e83e` — Merge Rubin training-set scaling tests

- **Full hash:** `af1e83ea5f705defa12096ad11f033caef0223b4`
- **Date:** 2026-08-20 · merge commit
- **Co-authored by:** no trailer
- **Cited in:** [A31](RESEARCH_HISTORY.md#a31) (Branch integration)
- **Files changed (12; A added, M modified, D deleted, R renamed):** M `calibrate_variability_scale.jl`, M `challenge/calibrate_variability_targets.jl`, A `challenge/check_chromatic_amp_beta.jl`, A [`challenge/subset_test_split.jl`](../../mock_data_generation/ad/subset_test_split.jl), M `diagnostic_amplitude.jl`, M `diagnostic_snr_compare.jl`, A `eval_cont_vs_specialist.jl`, A `plot_cont_vs_specialists.jl`, A `plot_scaling_law.jl`, A `run_scaling_test.sh`, M [`run_train_profile_year.sh`](../../training/ad/run_train_profile_year.sh), A `scaling_test_rubin.jl`

<a id="c-7e13580"></a>
### `7e13580` — Add Knigge BLR prediction workflows

- **Full hash:** `7e1358011618753498539b5fbaed01a43df1291e`
- **Date:** 2026-09-03
- **Co-authored by:** no trailer
- **Cited in:** [B12](RESEARCH_HISTORY.md#b12) (Knigge QSO/Seyfert prediction workflow)
- **Files changed (3; A added, M modified, D deleted, R renamed):** A `DCNN2_BLR/predict_knigge_qso.jl`, A `DCNN2_BLR/predict_knigge_seyfert.jl`, A `DCNN2_BLR/test_knigge_qso_prediction.jl`

```text
Add direct QSO PrepSpec inference, reconstruction-based Seyfert inference, and contract tests for the input readers, line-only reconstruction, network tensor construction, and CLI parsing.
```

