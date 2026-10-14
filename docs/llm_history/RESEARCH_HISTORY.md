# (D)CNN2 LLM research history

This document records how the (D)CNN2 accretion-disk (AD) and broad-line-region (BLR) inversion methods were built, expanding upon the original (D)CNN work published in Long+ 2025. It is meant to be the minimal context a future reader, human or LLM, needs to understand the detailed methods used in the research process: which scientific direction was given, which targeted change implemented it, and what was learned before the next step. It covers implementation rounds up to the models and data used in the paper. 

## How the work was done

Kirk Long set the scientific goals and directed every step. The working loop was:

1. **Kirk defines a small, targeted task.** This is usually a diagnosis to make, a hypothesis to test, or a specific change, often motivated by the previous round's results.
2. **An LLM coding agent plans the change.** The agent was Claude Code or OpenAI Codex. For larger changes it wrote a plan document, which Kirk reviewed and approved before implementation. Kirk frequently amended plans, requiring multiple rounds of back and forth refinement between the LLM and Kirk before implementation was approved to start. 
3. **The agent implements and validates the change.** On larger tasks it supervised a team of subagents, each making a narrowly scoped code change (for example Claude Sonnet subagents supervised by Claude Fable 5). Usually agents cross-checked each other, with Codex often being used as an adverserial reviewer for changes proposed by Claude. Validation used smoke tests, regression or golden-reference checks, and small local training runs.
4. **Kirk reviews code and outputs.** He ran the large data-generation and training jobs on the CU Boulder Alpine cluster. He decided what to promote, revert, or try next, and designed the next idea. New options were usually added default-off, A/B tested on identical data, and promoted only after Kirk approved the result.

Git commits served as checkpoints before risky experiments, and later work used feature branches. For the BLR program Kirk introduced a **shared ledger**. Every agent claimed a task, recorded its branch, acceptance command, result, and commit, and checked it off, so any model could pick up the work without re-reading the whole context. The AD ledger below reconstructs the earlier AD work in the same format, which was originally completed in a more ad-hoc, less organized way, but which still recorded the same information in various scattered logs.

**Attribution.** Unless a record explicitly says otherwise, every decision recorded here was Kirk's. The "Direction" line in each entry records what Kirk asked for or decided, quoted where a session log preserves his words. Where a log shows that an agent proposed an idea and Kirk approved it, the entry says so. The model that implemented each round is identified from, in order of reliability:

- `Co-Authored-By` trailers on Git commits;
- local Codex session logs, which record the model name;
- the BLR ledger's `Actor` fields;
- contemporaneous Claude Code project notes.

When no source identifies the model, the entry says **not recorded**.

**Full records.** Linked reports under [`docs/llm_history/originals/`](originals/) are preserved as they were written, except that in the public release, cluster account identifiers and local paths are masked (e.g. `<user>`, `<scratch>`, `<repo>`) and a few dead local-file links point to the files' current locations. Commands and paths inside them describe the repository layout of that time, and several carry later "critical update" banners. Read them as history, not current instructions.

**Commits.** Commit hashes refer to the private development repository. Each links to [RESEARCH_HISTORY_COMMITS.md](RESEARCH_HISTORY_COMMITS.md), which preserves the commit's full message, date, co-author trailer, and changed files, and links back to the entries that cite it.

## Overarching science goals Kirk guided models to implement

- **G1. Realistic, physically consistent synthetic AD data for Rubin/LSST.**
  - *Transfer functions:* Novikov–Thorne disk transfer functions plus Gaussian and exponential shape families, with chromatic delays.
  - *Driving lightcurves:* damped-random-walk and bending power-law, tied to black-hole mass.
  - *Contamination and redshift:* diffuse-continuum BLR contamination, and redshifts up to z ≈ 2.
  - *Observations:* WFD and DDF cadences, depths, noise, and source brightnesses.
  - *Consistency:* the targets and the forward model must keep the inter-band response amplitudes that real observations would carry.
- **G2. An architecture that inverts sparse multiband photometry into per-band responses.** Recover Ψ(τ) for all six bands on a common lag grid from irregular, gapped lightcurves, without being given the driving lightcurve. Learn the driver internally through an auxiliary head.
- **G3. Train toward the quantities that matter, and evaluate honestly.**
  - *Fixed metric:* use a fixed physical metric (W1) for monitoring and model selection.
  - *Targeted losses:* add losses aimed at measured failures (delay moments, tails, negative-lag leakage, band imbalance).
  - *Stopping and generalization:* stop training when learning stops, regularize against memorization, and report held-out results from ensembles.
- **G4. Generalize across survey mode and campaign length, and quantify data needs.**
  - *Survey modes and baselines:* WFD and DDF at 1, 3, and 10 year baselines, and one model for any baseline from 1 to 10 years.
  - *Data needs:* test whether more training data would still help.
- **G5. Recover velocity-resolved BLR maps Ψ(τ, v) from spectroscopic campaigns.**
  - *Data:* simulate physical and parametric velocity-delay maps under varied observing campaigns.
  - *Model:* extend the network to a 2D output, and overcome mean-map collapse.
  - *Scale-up:* establish how many independent maps are needed, build a production ensemble, and apply it to externally prepared spectra.
- **G6. Reproducible, scalable machinery.** HPC launchers, pinned software environments, deterministic and resumable generation, golden-reference regression checks, and checkpointed training. These make the experiments repeatable but do not by themselves make scientific claims.

---

## Ledger A — Accretion disk (AD)

| ID          | Round                                                                   | Goal   | Date          | Implemented by                         | Outcome                        |
| ----------- | ----------------------------------------------------------------------- | ------ | ------------- | -------------------------------------- | ------------------------------ |
| [A00](#a00) | Starting point: disk physics, BLR contamination, DCNN baseline          | G1     | Feb 2026      | Kirk                                   | Base code                      |
| [A01](#a01) | Rubin/LSST synthetic observation pipeline                               | G1     | 02-18         | Claude Sonnet 4.6                      | Adopted                        |
| [A02](#a02) | GPU DRW gap-filling cache                                               | G1     | 02-23         | Claude Sonnet 4.6                      | Retired (A12)                  |
| [A03](#a03) | Alpine HPC generalization and SLURM fixes                               | G6     | 02-25 – 03-03 | Claude Sonnet 4.6                      | Adopted                        |
| [A04](#a04) | Plateau diagnosis: truncated output grid and support-weighted loss      | G3     | 03-04         | Claude Code (model not recorded)       | Adopted                        |
| [A05](#a05) | Chromatic TFs and dual-head CNN with auxiliary driving head             | G1, G2 | 03-18 – 03-20 | Claude Code (Opus 4.6 checkpoint)      | Adopted                        |
| [A06](#a06) | Mean-prediction collapse: colour channels, normalization, crossed pools | G1, G2 | 03-24 – 03-29 | Claude Code (model not recorded)       | Partly superseded              |
| [A07](#a07) | Mixed-class toy generator (AD + Gaussian + exponential)                 | G1     | 04-05         | Claude Opus 4.6                        | Adopted                        |
| [A08](#a08) | Delay-balanced AD sampling and moment-aware loss                        | G1, G3 | 04-06         | Codex (gpt-5.4)                        | Adopted                        |
| [A09](#a09) | U-Net cross-attention decoder                                           | G2     | 04-06 – 04-07 | Codex (gpt-5.4)                        | Superseded by A10              |
| [A10](#a10) | Progressive multiscale attention decoder; 28k mixed-class training      | G2     | 04-07 – 04-08 | Codex (gpt-5.4); Claude Opus 4.6 fixes | **Production architecture**    |
| [A11](#a11) | Pure-Ψ_AD targets on the full −30…199.5 d grid                          | G1     | 04-10         | Codex (gpt-5.4)                        | Adopted                        |
| [A12](#a12) | Fixed W1 metric tracked during training                                 | G3     | 04-10 – 04-11 | Codex (gpt-5.4)                        | Adopted                        |
| [A13](#a13) | Toy-versus-realistic bridge experiments                                 | G1     | 04-11 – 04-15 | Codex (gpt-5.4)                        | Hourly latent sampling adopted |
| [A14](#a14) | WFD/DDF realism calibration                                             | G1     | 04-15 – 04-16 | Codex (gpt-5.4)                        | Adopted                        |
| [A15](#a15) | Mixed-density cadence curriculum                                        | G4     | 04-16 – 04-17 | Codex (gpt-5.4)                        | No gain; not adopted           |
| [A16](#a16) | Survey-profile and baseline generation/training workflow                | G4, G6 | 04-16 – 04-20 | Codex (gpt-5.4)                        | Adopted                        |
| [A17](#a17) | Critical target-normalization bug: loader fix                           | G1     | 04-21         | Codex (gpt-5.4)                        | Partial fix (A18)              |
| [A18](#a18) | Ratio-preserving targets at generation                                  | G1     | 07-11 – 07-12 | Claude Fable 5                         | Adopted                        |
| [A19](#a19) | W1-gated autostop and checkpointing                                     | G3     | 07-15         | Claude Opus 4.8                        | Adopted                        |
| [A20](#a20) | Per-band loss reweighting                                               | G3     | 07-17 – 07-18 | Claude Fable 5; Opus 4.8               | `per_sample` default           |
| [A21](#a21) | AD-targeted loss terms and continuous chromatic amplitude prior         | G1, G3 | 07-18 – 07-19 | Claude Fable 5 with Sonnet subagents   | Adopted                        |
| [A22](#a22) | Conditional flow head for uncertainty                                   | G3     | 07-19 – 07-20 | Claude Fable 5 with Sonnet subagents   | Paused; not used               |
| [A23](#a23) | Fractional-flux forward response with preserved band amplitudes         | G1     | 07-21         | Codex (GPT-5.6-sol)                    | Adopted                        |
| [A24](#a24) | Recentred amplitude prior; recalibrated variability scale               | G1     | 07-24         | Claude Opus 5                          | Adopted (`va` data)            |
| [A25](#a25) | PyCall → PythonCall migration with golden-reference checks              | G6     | 07-24 – 07-25 | Claude Opus 5                          | Adopted                        |
| [A26](#a26) | Reproducible BLR-contamination randomness                               | G1, G6 | 07-24 – 07-25 | Claude Opus 5                          | Adopted                        |
| [A27](#a27) | Autostop rewrite; augmentation and weight-decay regularizers            | G3     | 07-24 – 07-27 | Claude Opus 5                          | Adopted (`aug` models)         |
| [A28](#a28) | Continuous 1–10 yr training data                                        | G4     | 08-07 – 08-10 | Claude Opus 5; Codex review            | Adopted (`cont` models)        |
| [A29](#a29) | Training-set scaling test                                               | G4     | 08-11 – 08-12 | Claude Opus 5                          | Measured                       |
| [A30](#a30) | Continuous-versus-specialist evaluation and legacy-data guard           | G4     | 08-13         | Claude Opus 5                          | Measured; guard adopted        |
| [A31](#a31) | Merge of the variable-length and scaling branches                       | G4, G6 | 08-20         | Codex (GPT-5.6-sol)                    | Merged                         |

All dates are 2026. Production AD models (paper): `unet_attn_prog_tuned_ms` dual-head ensembles trained on the `va` datasets with the A19–A21 and A27 settings, for DDF 1/3/10 yr and cont and WFD 10 yr and cont.

<a id="a00"></a>

### A00 — Starting point (February 2026)

- **Direction:** Kirk's initial plan ([challenge/PLAN.txt](originals/challenge/PLAN.txt)) was to generate Rubin-like training samples close to the data-challenge simulations, add Rubin noise and cadence, and train at scale on Alpine.
- **Change:** generated the Novikov–Thorne disk transfer functions (`ADtransfer.jl`, 2026-02-13, with GR corrections, following Fagin+2025), added BLR contamination with self-consistent redshift, and modified Kirk's original (human-written) (D)CNN training code from Long et al. (2025).
- **By:** Kirk (commits [`caf4075`](RESEARCH_HISTORY_COMMITS.md#c-caf4075), [`a3d3daa`](RESEARCH_HISTORY_COMMITS.md#c-a3d3daa)) and Claude Opus 4.6 (used in generating `ADtransfer.jl`). `CLAUDE.md` project guidance was added the same day (commit[`4593be5`](RESEARCH_HISTORY_COMMITS.md#c-4593be5), Claude Opus 4.6).

<a id="a01"></a>

### A01 — Rubin/LSST synthetic observation pipeline (02-18)

- **Direction:** Kirk: turn dense theory lightcurves into Rubin observations using the cadence and noise model supplied by Weixiang Yu.
- **Change:** end-to-end generator that applies the LSST cadence (from a cadence table) and the LSE-40 photometric noise model. Only the noisy downsampled observations, transfer functions, driving lightcurve, and parameters are stored. Sharded launcher and merger.
- **Outcome:** this became the observation stage of every later AD dataset.
- **By:** Claude Sonnet 4.6 ([`7588e12`](RESEARCH_HISTORY_COMMITS.md#c-7588e12)).

<a id="a02"></a>

### A02 — GPU DRW gap-filling cache (02-23)

- **Direction:** Kirk: gap-fill sparse lightcurves with damped-random-walk conditional draws without 180k serial Python calls during training.
- **Change:** batched JAX/tinygp DRW fitting and pathwise sampling into an HDF5 cache read by the loader.
- **Outcome:** two bugs found on 03-20 (an inverted kernel scale and a mis-unpacked `condition()` result) had produced ±60 mag gap fills. The bugs were fixed, but Kirk later retired DRW gap-filling in favour of linear interpolation (A11).
- **By:** Claude Sonnet 4.6 ([`72703cc`](RESEARCH_HISTORY_COMMITS.md#c-72703cc)); the bug fix is in checkpoint [`c7480c1`](RESEARCH_HISTORY_COMMITS.md#c-c7480c1).

<a id="a03"></a>

### A03 — Alpine HPC generalization (02-25 – 03-03)

- **Direction:** Kirk: make every entry point run on Alpine A100 nodes as well as locally.
- **Change:** a `--local false` mode for larger batches and channel counts and scratch paths. Portable `SCRIPT_DIR` resolution under SLURM; conda-activate argument, depot-path, and `--project` fixes.
- **By:** Claude Sonnet 4.6 ([`062ac7f`](RESEARCH_HISTORY_COMMITS.md#c-062ac7f), [`7c810e0`](RESEARCH_HISTORY_COMMITS.md#c-7c810e0), [`4fae61b`](RESEARCH_HISTORY_COMMITS.md#c-4fae61b), [`d1f4001`](RESEARCH_HISTORY_COMMITS.md#c-d1f4001), [`9994b52`](RESEARCH_HISTORY_COMMITS.md#c-9994b52), and others).

<a id="a04"></a>

### A04 — Plateau diagnosis: truncated output and support-weighted loss (03-04)

- **Direction:** Kirk: find out why validation loss plateaus after a few epochs.
- **Change:** the diagnosis found that 98.5% of target bins were near zero, so MSE rewarded predicting zeros. The output was truncated to the transfer-function support (`nT_out`). A support-weighted loss (support ×10, zero region ×0.1) with total-variation and curvature smoothing was added.
- **Report:** [diagnostic_notes.txt](originals/old_planning_files/diagnostic_notes.txt), [plan_3_12_vsCode.md](originals/old_planning_files/plan_3_12_vsCode.md).
- **By:** Claude Code (model not recorded); included in [`c7480c1`](RESEARCH_HISTORY_COMMITS.md#c-c7480c1).

<a id="a05"></a>

### A05 — Chromatic TFs and dual-head CNN (03-18 – 03-20)

- **Direction:** Kirk: the network must learn wavelength-dependent responses and the driving signal without being given the driver as an input.
- **Change:** simple-shape TFs became chromatic (80% noisy λ^(4/3) delay scaling, 20% random). `DualHeadCNN` was added: a shared encoder, a TF decoder, and an auxiliary driving-lightcurve decoder supervised only in training. Filter sizes were capped, ELU activations used, and a train/test leakage fix split by physical sample.
- **Report:** [chromatic_tfs_and_driving_head.md](originals/old_planning_files/chromatic_tfs_and_driving_head.md), [auxiliary_head_plan.md](originals/old_planning_files/auxiliary_head_plan.md).
- **By:** Claude Code. Checkpoint [`c7480c1`](RESEARCH_HISTORY_COMMITS.md#c-c7480c1) is co-authored by Claude Opus 4.6.

<a id="a06"></a>

### A06 — Mean-prediction collapse investigation (03-24 – 03-29)

- **Direction:** Kirk: find out why every ensemble member predicts nearly the same TF regardless of input (mean-collapse problem).
- **Change:** tested input colour channels and several target normalizations, and built crossed TF×driving pools so each TF is seen with many drivers.
- **Outcome:** none fully fixed the collapse. The test of keeping per-band normalized targets was later found to be a critical error (A17/A18). The crossed pools were committed ([`be73d75`](RESEARCH_HISTORY_COMMITS.md#c-be73d75)) but not used for production.
- **Report:** [plan_color_channels_and_refband_norm.md](originals/old_planning_files/plan_color_channels_and_refband_norm.md).
- **By:** Claude Code (model not recorded).

<a id="a07"></a>

### A07 — Mixed-class toy generator (04-05)

- **Direction:** Kirk: train on a mix of physical AD and analytic Gaussian/exponential TFs.
- **Change:** a toy generator with `--ad_frac`/`--exp_frac`. AD TFs use rejection-sampled Novikov–Thorne disks.
- **Outcome:** Gaussian/exponential recovery was good (r = 0.98), but AD recovery was much worse (r = 0.86). This set up A08–A10.
- **By:** Claude Opus 4.6 ([`c05d4eb`](RESEARCH_HISTORY_COMMITS.md#c-c05d4eb)).

<a id="a08"></a>

### A08 — Delay-balanced AD sampling and moment-aware loss (04-06)

- **Direction:** Kirk: "debugging why this methodology … works for gaussian and exponential samples but *not* accretion disk samples". Kirk approved Codex's diagnosis and asked that a general MSE term be kept alongside any new moment losses.
- **Change:** AD pool draws balanced across mean-delay bins. Weighted mean, width, and skew moment losses were added to MSE.
- **Report:** [codex_plan_4_5.txt](originals/codex_plan_4_5.txt).
- **By:** Codex, gpt-5.4 ([`e02aeb9`](RESEARCH_HISTORY_COMMITS.md#c-e02aeb9)).

<a id="a09"></a>

### A09 — U-Net cross-attention decoder (04-06 – 04-07)

- **Direction:** dual-head training matched single-head training without seeing the driver, which Kirk judged a success. Losses still dropped fast and then plateaued. Kirk proposed replacing the three-branch decoder with a skip-connection, U-Net-style design and chose Codex's proposed cross-attention variant. The previous state was Git-checkpointed for reversion.
- **Change:** the opt-in `unet_attn` architecture. The plateau/LR-reduction logic was fixed so runs continue after an LR drop. Kirk raised the mean-lag moment weight.
- **By:** Codex, gpt-5.4 ([`c483f3f`](RESEARCH_HISTORY_COMMITS.md#c-c483f3f), [`3a058bc`](RESEARCH_HISTORY_COMMITS.md#c-3a058bc)).

<a id="a10"></a>

### A10 — Progressive multiscale attention decoder (04-07 – 04-08)

- **Direction:** Kirk asked for a concrete plan for Codex's proposed U-net cross-attention variant (see above): a true progressive lag-space U-Net with multi-head attention. He then asked for a 28k dataset (50% AD, 25% Gaussian, 25% exponential) to train it on.
- **Change:** `unet_attn_prog_tuned_ms`: a progressive lag decoder with auxiliary multiscale supervision heads and a direct moment loss.
- **Outcome:** on the 28k mixed set, mean-delay MAE fell from 0.64 to 0.56 d and r rose from 0.948 to 0.962. Mixing in analytic shapes did not hurt AD recovery (and likely helped). **This is the production AD architecture.**
- **By:** Codex, gpt-5.4 (architecture). Claude Opus 4.6 fixed the loader/log messages and made checkpoint commit [`75b295c`](RESEARCH_HISTORY_COMMITS.md#c-75b295c).

<a id="a11"></a>

### A11 — Pure-Ψ_AD targets on the full output grid (04-10)

- **Direction:** the realistic-data runs showed a renewed loss "elbow". Codex found a target mismatch, and Kirk decided "we should be recovering pure Ψ_AD samples". Kirk set the output range to cover redshifted lags (to 150 d and beyond), kept negative lags, and asked for shape-family BLR examples matched to the output space. He chose controlled chromatic jitter rather than fully random chromatic scaling, and forced `n_augment=1` under `--no_drw`.
- **Change:** native pure transfer functions stored and selected as targets. Output grid −30…199.5 d at 0.5 d. Parallel sharded AD-pool generation.
- **Report:** [RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md](originals/RUBIN_NATIVE_PURE_IMPLEMENTATION_PLAN.md).
- **By:** Codex, gpt-5.4 ([`be73d75`](RESEARCH_HISTORY_COMMITS.md#c-be73d75), [`4f039f8`](RESEARCH_HISTORY_COMMITS.md#c-4f039f8)).

<a id="a12"></a>

### A12 — Fixed W1 metric during training (04-10 – 04-11)

- **Direction:** Kirk noticed step-like loss curves and accepted Codex's argument that the scheduled loss is non-stationary. He chose the 1-Wasserstein distance (W1) as the fixed metric, asked for it to be plotted live beside the loss, and asked for it to be saved with the loss history.
- **Change:** per-epoch train/validation W1 saved in `losses.jld2` and shown in a two-panel live plot. Diagnostics report mean-delay scatter.
- **By:** Codex, gpt-5.4 ([`3dacda0`](RESEARCH_HISTORY_COMMITS.md#c-3dacda0)).

<a id="a13"></a>

### A13 — Toy-versus-realistic bridge experiments (04-11 – 04-15)

- **Direction:** the realistic Rubin data scored far below the toy data. Kirk designed a one-difference-at-a-time bridge: real cadence table, full output grid, observer-frame redshift up to z ≈ 2, broken power-law drivers, true AD redshift physics, and BLR contamination. He then hypothesized that daily rasterization hid sub-day timing and asked for hourly (24×) latent sampling before observation.
- **Change:** each difference added to the toy generator in turn, then sub-day latent sampling (`latent_steps_per_day=24`).
- **Outcome:** hourly sampling was adopted. Conclusions from these runs are confounded by the normalization bug found in A17. Proposed model-side timing changes were not implemented.
- **Report:** [RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md](originals/RUBIN_ARCHITECTURE_INVESTIGATION_NOTES.md), [RUBIN_SUBDAY_TIMING_PLAN.md](originals/RUBIN_SUBDAY_TIMING_PLAN.md).
- **By:** Codex, gpt-5.4 ([`0a9c5c3`](RESEARCH_HISTORY_COMMITS.md#c-0a9c5c3)).

<a id="a14"></a>

### A14 — WFD/DDF realism calibration (04-15 – 04-16)

- **Direction:** Kirk asked to match the remaining statistical differences from the challenge's sample lightcurves. These were the negative-lag fraction (~5%), chromatic jitter, observer-frame delay balance across redshift, survey-specific cadence, source brightness, and variability amplitude. He kept the WFD cadence table as is and asked for a DDF table built from the DDF sample lightcurves. Kirk set the brightness backoff rate (about 1–2 in 16 samples) and asked for variability amplitudes measured from the data.
- **Change:**
  - survey cadence and mean-magnitude profiles (DDF table from the challenge sample lightcurves);
  - σ_excess-calibrated variability scale;
  - observer-frame lag balancing, 5% negative simple lags, and chromatic jitter.
- **Report:** [training_data_differences.md](originals/challenge/training_data_differences.md), [toy_data_capability_plan.md](originals/challenge/toy_data_capability_plan.md).
- **By:** Codex, gpt-5.4 ([`0a9c5c3`](RESEARCH_HISTORY_COMMITS.md#c-0a9c5c3)).

<a id="a15"></a>

### A15 — Mixed-density cadence curriculum (04-16 – 04-17)

- **Direction:** Kirk, from his earlier (D)CNN result that denser training data can help, proposed training WFD models partly on denser-than-WFD sampling. The run was 25 epochs mixed, then 25 epochs native, implemented by calling the existing training loop twice.
- **Outcome:** no improvement; not adopted.
- **By:** Codex, gpt-5.4 ([`0a9c5c3`](RESEARCH_HISTORY_COMMITS.md#c-0a9c5c3)).

<a id="a16"></a>

### A16 — Survey-profile and baseline workflow (04-16 – 04-20)

- **Direction:** Kirk: generate and train WFD and DDF datasets at 10, 3, and 1 year on Alpine, with overridable scratch paths and explicit version flags.
- **Change:** 10 yr parent generation with 3 yr and 1 yr time-trims, SLURM generation and training wrappers, and `DATA_VERSION`/`MODEL_VERSION` handling.
- **By:** Codex, gpt-5.4 ([`b7f9890`](RESEARCH_HISTORY_COMMITS.md#c-b7f9890), [`5eb80e8`](RESEARCH_HISTORY_COMMITS.md#c-5eb80e8), [`241f1b6`](RESEARCH_HISTORY_COMMITS.md#c-241f1b6)).

<a id="a17"></a>

### A17 — Critical target-normalization bug, loader fix (04-21)

- **Direction:** while plotting challenge predictions, Kirk asked how targets were normalized and found that the loader rescaled every band to the same area. This erased the inter-band amplitude ratios that he had "explicitly decided" to keep. He had the bug documented as critical, stale plans marked, and the loader fixed so that one u-band scale applies to all bands.
- **Report:** [RUBIN_CRITICAL_NORMALIZATION_FIX.md](originals/RUBIN_CRITICAL_NORMALIZATION_FIX.md).
- **By:** Codex, gpt-5.4 ([`1f5b6d9`](RESEARCH_HISTORY_COMMITS.md#c-1f5b6d9)).

<a id="a18"></a>

### A18 — Ratio-preserving targets at generation (07-11 – 07-12)

- **Direction:** Kirk: finish the critical fix before any further scientific training.
- **Change:** the root cause was in `ADtransfer.jl`, whose per-band division of the response weight map flattened band sums. It now accumulates the absolute response and reference-band (u) normalizes. All generators store u-normalized targets. BLR-contaminated targets were rebuilt consistently. A dataset gate (`check_tf_normalization.jl`) was added. All earlier datasets and models were declared invalid for science.
- **By:** Claude Fable 5 ([`b01e811`](RESEARCH_HISTORY_COMMITS.md#c-b01e811)). The same day Kirk asked for the upgrade to BroadLineRegions 0.4.0 for speed (bit-identical maps; [`fec7013`](RESEARCH_HISTORY_COMMITS.md#c-fec7013)).

<a id="a19"></a>

### A19 — W1-gated autostop and checkpointing (07-15)

- **Direction:** Kirk asked that the W1 metric be used as the metric for the autostop and checkpointing criteria.
- **Change:** early stopping, LR reduction, and best-checkpoint selection now use validation W1 rather than the non-stationary scheduled training loss.
- **By:** Claude Opus 4.8 ([`67b9c07`](RESEARCH_HISTORY_COMMITS.md#c-67b9c07)).

<a id="a20"></a>

### A20 — Per-band loss reweighting (07-17 – 07-18)

- **Direction:** after A18, validation W1 regressed (1.49 → 2.17 d) because ratio-preserving targets made MSE weighted by squared amplitude, so the red bands dominated. Kirk approved an A/B of band weightings that derive only from the true targets.
- **Outcome:** `per_sample` weighting restored W1 to 1.572 d (MAE −22–28% in every band) and became the default. A global `mean` weighting was rejected.
- **By:** Claude Fable 5 ([`281bfc7`](RESEARCH_HISTORY_COMMITS.md#c-281bfc7)); Claude Opus 4.8 promoted the default after Kirk's Alpine A/B ([`e87f6aa`](RESEARCH_HISTORY_COMMITS.md#c-e87f6aa)).

<a id="a21"></a>

### A21 — AD-targeted losses and continuous amplitude prior (07-18 – 07-19)

- **Direction:** a per-subset analysis showed AD W1 was much worse than for analytic shapes, with misallocated tails, about 1% negative-lag leakage, and a bimodal amplitude-ratio prior. Kirk approved a written plan and an A/B before promotion.
- **Change:**
  - differentiable W1, log-domain tail, and gated negative-lag penalty terms;
  - per-sample continuous chromatic-area exponent β drawn on keyed side RNGs, so the lightcurves are otherwise unchanged;
  - a per-subset analysis tool.
- **Outcome:** validation W1 1.527 → 1.398 d, AD-subset W1 1.831 → 1.597 d, negative-lag leakage reduced 11×. Weights 0.2/0.1/1.0 became the defaults.
- **Report:** [PLAN_LOSS_AND_DATA_IMPROVEMENTS.md](originals/PLAN_LOSS_AND_DATA_IMPROVEMENTS.md).
- **By:** Claude Fable 5 supervising Sonnet subagents ([`7183e07`](RESEARCH_HISTORY_COMMITS.md#c-7183e07), [`5282284`](RESEARCH_HISTORY_COMMITS.md#c-5282284)).

<a id="a22"></a>

### A22 — Conditional flow head for uncertainty (07-19 – 07-20)

- **Direction:** Kirk asked to test a generative uncertainty head on an isolated branch, to be merged only if it succeeded.
- **Change:** a RealNVP-style conditional flow on the frozen backbone's predictions, with a conditioning cache, training, posterior sampling, and simulation-based calibration (SBC) checks.
- **Outcome:** no configuration passed the global calibration criterion. Kirk paused the work; it is not part of the paper's models.
- **By:** Claude Fable 5 supervising Sonnet subagents ([`ff9595b`](RESEARCH_HISTORY_COMMITS.md#c-ff9595b) … [`2417e4e`](RESEARCH_HISTORY_COMMITS.md#c-2417e4e), branch `flow-head`).

<a id="a23"></a>

### A23 — Fractional-flux forward response with preserved amplitudes (07-21)

- **Direction:** shapes and mean delays were right but inter-band amplitude ratios were not. While planning cheap architecture fixes (written up as a ranked plan for "lesser models" at Kirk's request), a parallel Codex report showed that the lightcurve generator still normalized each band's kernel. The amplitudes were therefore absent from the inputs. Kirk: "Fix it and check everything for consistency". When the first fix graded BLR-contaminated samples on the contaminated response, Kirk corrected it: "I want the model to learn to *ignore* BLR contamination!"
- **Change:** an additive fractional-flux forward response with one reference-band normalization, so the observations carry the band amplitude ratios. The BLR-contaminated response generates the data; pure Ψ_AD remains the training target. A positivity limiter was smoke-tested on DDF.
- **Report:** [FIX_AMPLITUDE_PLAN.md](originals/FIX_AMPLITUDE_PLAN.md).
- **By:** Codex, GPT-5.6-sol ([`1d59ac5`](RESEARCH_HISTORY_COMMITS.md#c-1d59ac5)).

<a id="a24"></a>

### A24 — Recentred amplitude prior and recalibrated variability (07-24)

- **Direction:** Kirk asked why the first amplitude-fixed run lost about 1 d of W1.
- **Outcome:** amplitude ratios were now recovered (r = 0.82–0.89). The regression came from two data errors:
  - the area-exponent prior pointed the wrong way, since it reused the λ^(4/3) delay exponent;
  - the variability scale of 0.35 from a 100-sample pilot was about half the target.
- **Change:** β ~ U(−1.13, 0.61), and per-survey variability scales recalibrated on merged 10-year sets (DDF 0.53, WFD 0.51). The production `va` datasets were generated with these settings.
- **By:** Claude Opus 5 ([`c2dc55c`](RESEARCH_HISTORY_COMMITS.md#c-c2dc55c)).

<a id="a25"></a>

### A25 — PyCall → PythonCall migration (07-24 – 07-25)

- **Direction:** Kirk: local generation segfaulted under Python 3.12 (a PyCall finalizer bug). Fix it in a way that survives Alpine's Python upgrades.
- **Change:**
  - golden-reference dataset comparison built first;
  - a typed Julia↔Python boundary with a 166-assertion boundary test;
  - CondaPkg-declared Python environment;
  - Alpine environment shim. Output was bit-identical at a fixed Python, and within ≤3 ULP across environments.
- **Report:** [test/golden/README.md](originals/test/golden/README.md).
- **By:** Claude Opus 5 ([`9698ef4`](RESEARCH_HISTORY_COMMITS.md#c-9698ef4) … [`be82b2f`](RESEARCH_HISTORY_COMMITS.md#c-be82b2f), plus Alpine shim fixes [`d650108`](RESEARCH_HISTORY_COMMITS.md#c-d650108), [`75df0c4`](RESEARCH_HISTORY_COMMITS.md#c-75df0c4), [`8d99993`](RESEARCH_HISTORY_COMMITS.md#c-8d99993)).

<a id="a26"></a>

### A26 — Reproducible BLR-contamination randomness (07-24 – 07-25)

- **Direction:** Kirk approved fixing this as a separate branch after the PythonCall migration (A25) showed that BLR samples did not reproduce at a fixed seed.
- **Change:** BLR parameters and cloud Monte Carlo draws moved to keyed side RNGs. The stored Ψ_BLR is now the same realization that generated the lightcurves; previously it was not, which affected diagnostics but not training targets.
- **By:** Claude Opus 5 ([`39730b0`](RESEARCH_HISTORY_COMMITS.md#c-39730b0), merged [`f110855`](RESEARCH_HISTORY_COMMITS.md#c-f110855)).

<a id="a27"></a>

### A27 — Autostop rewrite and regularizers (07-24 – 07-27)

- **Direction:** Kirk: models "always burn the full 100 epochs" though they look converged early.
- **Change:**
  - *Autostop:* the old rule doubled patience and only detected worsening. It became a trailing-mean plateau detector with LR halving and a minimum relative improvement (`autostop_min_delta`).
  - *Regularizers:* validation W1 flattened while training W1 kept falling, so per-batch input-noise augmentation and AdamW weight decay were added, default off pending an A/B.
- **Outcome:** the A/B on identical data favoured `--aug_noise_frac 0.05 --weight_decay 1e-4` by about 8–10%. These settings define the production `aug` ensembles.
- **By:** Claude Opus 5 ([`d860445`](RESEARCH_HISTORY_COMMITS.md#c-d860445), [`dcd0a80`](RESEARCH_HISTORY_COMMITS.md#c-dcd0a80)).

<a id="a28"></a>

### A28 — Continuous 1–10 yr training data (08-07 – 08-10)

- **Direction:** Kirk asked whether one model could serve any baseline instead of 1/3/10 yr specialists. After the analysis showed the architecture was already length-agnostic, Kirk chose:
  - one span per object, drawn uniformly over 1–10 years;
  - both surveys;
  - the driving head kept, with a masked loss.
- **Change:**
  - per-object span resampling of the 10 yr parents;
  - an absence invariant: lightcurve and mask are exactly zero after the span, at every stage including augmentation;
  - a driving target centred on the observed window, with a validity-masked driving loss;
  - guards on span-assuming diagnostics.
- **By:** Claude Opus 5 ([`2090131`](RESEARCH_HISTORY_COMMITS.md#c-2090131), [`11ea7b9`](RESEARCH_HISTORY_COMMITS.md#c-11ea7b9), [`2e74bcb`](RESEARCH_HISTORY_COMMITS.md#c-2e74bcb), [`ba060a7`](RESEARCH_HISTORY_COMMITS.md#c-ba060a7), [`957e090`](RESEARCH_HISTORY_COMMITS.md#c-957e090)). Codex (GPT-5.6-sol) adversarially reviewed the implementation plan before coding.

<a id="a29"></a>

### A29 — Training-set scaling test (08-11 – 08-12)

- **Direction:** Kirk: is 50k samples enough, or is the lever elsewhere?
- **Change:** nested training subsets of one split with a fixed test set, model initialization, and hyperparameters. Points that run out of the epoch budget are flagged.
- **Outcome:** a saturating W1–N curve, used in the paper appendix.
- **By:** Claude Opus 5 ([`3d14baa`](RESEARCH_HISTORY_COMMITS.md#c-3d14baa), [`8ad2527`](RESEARCH_HISTORY_COMMITS.md#c-8ad2527)).

<a id="a30"></a>

### A30 — Continuous-versus-specialist evaluation and legacy-data guard (08-13)

- **Change:** an exact held-out split extractor (`subset_test_split.jl`) and a paired comparison of continuous and specialist ensembles. Launchers now require an explicit `--data_version`, after legacy `v1` data were found behind four stored prediction files.
- **Outcome:** continuous models were 1–8% worse than the specialists (though trained for fewer epochs); both kinds of model are reported.
- **By:** Claude Opus 5 ([`4774418`](RESEARCH_HISTORY_COMMITS.md#c-4774418), [`37f3334`](RESEARCH_HISTORY_COMMITS.md#c-37f3334), [`f80c649`](RESEARCH_HISTORY_COMMITS.md#c-f80c649)).

<a id="a31"></a>

### A31 — Branch integration (08-20)

- **Direction:** Kirk: "merge the variable-length-continuous and scaling-test branches into main … we have sufficiently tested them".
- **By:** Codex, GPT-5.6-sol, recorded as BLR ledger task [T22](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t22---integrate-variable-length-and-rubin-scaling-branches) ([`ad61142`](RESEARCH_HISTORY_COMMITS.md#c-ad61142), [`af1e83e`](RESEARCH_HISTORY_COMMITS.md#c-af1e83e)).

---

## Ledger B — Broad-line region (BLR)

The BLR program used the shared ledger from its start. Rows link to the full task records (actor, branch, acceptance command, evidence, deviations) in the [original ledger](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md). Every task in it was implemented by Codex. The ledger records the actor as "Codex / GPT-5", and session logs show GPT-5.6-sol for T00–T34. Omitted from this ledger:

- T17, which the preregistered sequence skipped;
- T22, an AD branch merge recorded as A31;
- T27, T35, and T36, which were figure work.

| ID          | Round                                                     | Date          | Outcome                           |
| ----------- | --------------------------------------------------------- | ------------- | --------------------------------- |
| [B00](#b00) | Initial velocity-resolved BLR plan                        | 07-31         | Rescoped by Kirk (B01)            |
| [B01](#b01) | Scope lock and shared ledger (T00)                        | 08-18         | Adopted                           |
| [B02](#b02) | Synthetic pipeline foundations (T01–T08)                  | 08-18         | Adopted                           |
| [B03](#b03) | 2,048-observation pilot (T09)                             | 08-18 – 08-19 | Failed diversity gate             |
| [B04](#b04) | Mean-collapse repair (T10–T16, T14)                       | 08-19         | Validation pass; narrow test miss |
| [B05](#b05) | Independent-map scaling study (T18–T20)                   | 08-19         | All fresh test gates pass         |
| [B06](#b06) | Alpine production pipeline (T21, T23–T26)                 | 08-20 – 08-24 | Adopted                           |
| [B07](#b07) | Physical cloud maps and disk-wind resolution (T28–T29)    | 08-24         | Adopted                           |
| [B08](#b08) | Fine-structure recovery (T30)                             | 08-25         | Improved; superseded by B09       |
| [B09](#b09) | Nested lag-conserving conditional head (T31)              | 08-27         | **Production head**               |
| [B10](#b10) | Signed-lag and hybrid morphologies, 100k dataset (T32)    | 08-27 – 08-28 | Adopted                           |
| [B11](#b11) | Hybrids capped at 25%; calibrated anti-aliasing (T33–T34) | 08-31         | **Production dataset**            |
| [B12](#b12) | Knigge QSO/Seyfert prediction workflow                    | 08-27 – 09-03 | Paper application                 |

Production BLR model (paper): the 10-member `conditional2d` ensemble trained on the `blr_100k_signed_hybrid25_v1` dataset.

<a id="b00"></a>

### B00 — Initial velocity-resolved BLR plan (07-31)

- **Direction:** Kirk: carry the DCNN2 architecture and data lessons back to velocity-resolved BLR reverberation mapping, with campaign simulators driven by real published epoch and error tables.
- **Change:** an 18-step plan: 51-channel velocity grid, a 2D (τ, v) head, campaign simulators, crossed design, and amplitude-preserving normalization. Each step was written to be self-contained for an independent LLM session.
- **By:** Claude Fable 5 ([`14d2a5b`](RESEARCH_HISTORY_COMMITS.md#c-14d2a5b)).

<a id="b01"></a>

### B01 — Scope lock and shared ledger (T00, 08-18)

- **Direction:** Kirk: "*mostly* implement these ideas … with one simplification". No real STORM/SAMP data yet; keep cadences survey-agnostic, with more realistic errors. Kirk then introduced the ledger: "I want to try a new approach where you and other AI models log your decisions to a shared file."
- **Change:** a locked mission and scope boundary covering:
  - analytic dense-daily and seasonal-weekly campaigns;
  - explicit uncertainty channels (158 input channels);
  - one padded ten-year model;
  - a stop at a measured pilot before any production decision.
- **Links:** [T00](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t00---shared-ledger-and-documentation-redirect).

<a id="b02"></a>

### B02 — Synthetic pipeline foundations (T01–T08, 08-18)

- **Direction:** Kirk: "Implement the plan."
- **Change:** each item below was a separately tested ledger task:
  - shared grids, tensor layout, and normalization invariants;
  - three transfer-function families (parametric virial, BLR.jl disk wind, BLR.jl clouds);
  - an analytic cadence and heteroscedastic-error simulator;
  - an amplitude-preserving forward model and crossed dataset;
  - a chunked tensor cache with physical-map split isolation;
  - a factorized (lag, velocity) head;
  - mass-weighted W1 and velocity losses with spectroscopy-aware augmentation;
  - a training entry point with an end-to-end smoke test.
- **Links:** [T01](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t01---common-grids-layouts-normalization-and-invariant-tests) · [T02](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t02---three-family-transfer-function-generation-and-pool) · [T03](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t03---analytic-cadence-and-uncertainty-simulator) · [T04](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t04---amplitude-preserving-forward-model-and-crossed-canonical-dataset) · [T05](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t05---tensor-cache-loader-split-logic-and-stop-ship-audit) · [T06](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t06---two-dimensional-model-head) · [T07](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t07---blr-losses-and-augmentation) · [T08](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t08---training-entry-point-and-end-to-end-smoke-test).

<a id="b03"></a>

### B03 — 2,048-observation pilot (T09, 08-18 – 08-19)

- **Direction:** Kirk had the pilot run on the local GPU.
- **Outcome:** of the three preregistered gates, the W1-improvement and centroid-correlation gates passed. The prediction/target variance-ratio gate failed (0.10 against >0.3), meaning predictions collapsed toward the mean map. Kirk blocked scaling until this was fixed.
- **Report:** [RESULTS_SYNTHETIC_PILOT_V1.md](originals/DCNN2_BLR/RESULTS_SYNTHETIC_PILOT_V1.md) · [T09](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t09---384-map--2048-observation-pilot-and-synthetic-evaluation).

<a id="b04"></a>

### B04 — Mean-collapse repair (T10–T16, T14; 08-19)

- **Direction:** Kirk: "draft a fix for the mean-collapse problem which is similar to what occurred in our accretion disk testing, then start implementing various ideas to test". Codex proposed a fixed-data, one-factor-at-a-time sequence evaluated only on validation, and Kirk approved it ("I concur").
- **Change:**
  - loss-component diagnostics;
  - contrast and variance-floor losses;
  - a local 2D head;
  - controlled ablations;
  - longer training;
  - a correspondence-aware covariance floor.
- **Outcome:** T16 was the first all-gates validation pass (variance ratio 0.33). Its one-time held-out test missed the variance gate by 0.0025 (0.2975), so the test split was retired.
- **Report:** [COLLAPSE_DIAGNOSTIC_BASELINE.md](originals/DCNN2_BLR/COLLAPSE_DIAGNOSTIC_BASELINE.md), [COLLAPSE_ABLATION_VALIDATION.md](originals/DCNN2_BLR/COLLAPSE_ABLATION_VALIDATION.md) · [T10](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t10---mean-collapse-diagnosis-and-fixed-data-experiment-design) · [T11](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t11---contrast-preserving-and-variance-floor-loss-ablations) · [T12](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t12---expressive-local-2d-output-head-ablation) · [T13](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t13---controlled-gpu-comparison-on-the-validation-split) · [T15](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t15---extended-combined-model-training) · [T16](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t16---stronger-correspondence-aware-diversity-constraint) · [T14](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t14---selected-repair-retraining-and-one-time-held-out-test).

<a id="b05"></a>

### B05 — Independent-map scaling study (T18–T20, 08-19)

- **Direction:** Kirk: "would increasing the training data size help this problem at all? have we considered that lever?"
- **Change:** a fresh preregistered 768-map pool with nested 267- and 534-map training sets sharing identical validation and test maps, trained with the frozen T16 objective.
- **Outcome:** doubling the number of independent maps cut validation W1 by 17.6%. The one-time fresh test passed all gates (W1 70% better than the mean map, centroid r = 0.92, variance ratio 0.47), resolving the collapse stop-ship.
- **Links:** [T18](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t18---fresh-nested-scaling-dataset-and-split-audit) · [T19](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t19---fixed-objective-small-versus-full-gpu-training) · [T20](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t20---one-time-fresh-held-out-evaluation).

<a id="b06"></a>

### B06 — Alpine production pipeline (T21, T23–T26; 08-20 – 08-24)

- **Direction:** Kirk asked for the following:
  - 50k generation and ensemble-training scripts following the AD conventions;
  - after jobs timed out silently: larger batches, no within-epoch printing, and several members trained per job so data loading is paid once;
  - the model directory as an explicit CLI argument;
  - persistent startup diagnostics, with self-erasing live plots of train and validation curves;
  - an eval-only ensemble artifact like the AD one.
- **Change:**
  - resumable sharded workers;
  - resident train/validation tensors with epoch resume and grouped members per GPU job;
  - `--model-dir`;
  - dual-metric live progress;
  - an ensemble-only evaluation artifact.
- **Links:** [T21](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t21---alpine-50k-sharded-generation-and-ensemble-training-scripts) · [T23](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t23---resident-blr-training-epoch-resume-and-grouped-gpu-arrays) · [T24](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t24---explicit-production-model-directory-argument) · [T25](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t25---persistent-startup-diagnostics-and-replaceable-dual-metric-progress) · [T26](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t26---blr-ensemble-only-evaluation-artifact).

<a id="b07"></a>

### B07 — Physical cloud maps and disk-wind resolution (T28–T29, 08-24)

- **Direction:** Kirk: cloud-family maps too often "look like noisy/unphysical messes"; make them more physical. He then set the cloud count to match the disk-wind quadrature, and raised the disk-wind resolution to 256×512 now that BroadLineRegions.jl is faster.
- **Change:**
  - Pancoast-style log priors, with an 80% type-1-oriented core geometry;
  - 100k/250k clouds per map for the short/long lag tiers;
  - a quality gate;
  - disk-wind quadrature 256×512, with an Alpine regeneration estimate.
- **Links:** [T28](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t28---cloud-family-physicality-and-monte-carlo-convergence) · [T29](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t29---disk-wind-resolution-and-alpine-regeneration-estimate).

<a id="b08"></a>

### B08 — Fine-structure recovery (T30, 08-25)

- **Direction:** Kirk: inversions "do well in the 1D collapses", but the model "is still clearly missing the finer picture in the 2D maps". He asked whether the loss over-weighted moments or the architecture was too simple. He chose which proposed experiments to run (merging two, dropping one) and ran the full test on Alpine himself.
- **Change:** validation detail metrics, opt-in per-sample image/gradient/curvature correspondence losses, exposed smoothing weights, and a deeper optional local-2D head.
- **Links:** [T30](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t30---fine-structure-recovery-experiment).

<a id="b09"></a>

### B09 — Nested lag-conserving conditional head (T31, 08-27)

- **Direction:** Kirk: the 2D model's 1D collapses were sometimes worse than the earlier 1D-only models, but "we should be building on the 1D version". He also asked for an image-similarity metric (NMSE) for ranking inversions, proposed adding it to the loss, and chose to "implement all of it at once" and test with three members.
- **Change:** the head predicts a normalized lag distribution times a conditional velocity distribution. The training objective adds image NMSE and lag-marginal NMSE/W1 terms. The schedule pretrains the lag path, warms up the velocity path, then fine-tunes jointly behind a lag-quality guard. **This is the production BLR head (`conditional2d`).**
- **Links:** [T31](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t31---nested-1d-conserving-image-loss-experiment).

<a id="b10"></a>

### B10 — Signed-lag and hybrid morphologies (T32, 08-27 – 08-28)

- **Direction:** Kirk proposed that, as in the AD case, about 10% of shape-based maps have negative lags. He asked for richer parametric shapes (ellipses with Gaussian or exponential widths, exponential decays, multiple blobs) and approved Codex's recommendations, including split-safe hybrids.
- **Change:** a native lag grid of −8…300 d with a signed-lag forward convention, five parametric subtypes, deterministic split-safe hybrid maps, and a 100k-observation dataset.
- **Links:** [T32](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t32---signed-lag-morphology-expansion-and-split-safe-hybrid-dataset).

<a id="b11"></a>

### B11 — Hybrid cap and calibrated anti-aliasing (T33–T34, 08-31)

- **Direction:** Kirk: "cap hybrids at 25% of the dataset size, and increase the number of the other samples to compensate". He then suggested a smoothing function, rather than doubled resolution, against numerical noise, "applied consistently on both lightcurve generation and transfer function map".
- **Change:** hybrids at 25% within the fixed 18,750-map / 100,000-observation contract. A mass-preserving anti-aliasing step is calibrated against doubled-resolution maps per family and tier and applied identically to the forward model and the target. **This is the production dataset (`blr_100k_signed_hybrid25_v1`).**
- **Report:** [physical anti-aliasing calibration](originals/DCNN2_BLR/artifacts/physical_antialias_calibration_v2/REPORT.md) · [T33](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t33---cap-hybrids-at-25-while-preserving-the-100k-dataset) · [T34](originals/DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md#t34---calibrated-physical-map-anti-aliasing-with-forwardtarget-identity).

<a id="b12"></a>

### B12 — Knigge QSO/Seyfert prediction workflow (08-27 – 09-03)

- **Direction:** Kirk: repeat the final test of the first (D)CNN paper, inverting the Knigge QSO and Seyfert spectral time series. He specified the PrepSpec continuum-subtracted files as the input and asked for net (signed) responses to be checked for negative-lag power.
- **Change:** prediction workflows for the direct QSO input and the reconstructed Seyfert input. These have different provenance and must not be treated as equivalent measurements.
- **By:** Codex, GPT-5.6-sol (08-27) and GPT-5.6-luna (09-02) sessions ([`7e13580`](RESEARCH_HISTORY_COMMITS.md#c-7e13580)).
