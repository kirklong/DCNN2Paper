# (D)CNN2

Code, trained models, and small data samples for the (D)CNN2 paper: a dual-head convolutional network that inverts reverberation-mapping data into transfer functions. The products here cover two use cases:

- **Accretion disk (AD) reverberation mapping:** Takes as input Rubin/LSST six-band (*ugrizy*) photometric lightcurves and produces one transfer function Ψ(τ) per band, plus (optionally) an estimate (usually not that good) for the driving lightcurve.
- **Broad-line region (BLR) reverberation mapping:** Takes as input velocity-resolved spectroscopic lightcurves plus a continuum lightcurve and produces a 2D transfer map Ψ(τ, v), plus (optionally) an estimate (usually not that good) for the driving lightcurve.

> **Paper:** TO-DO: citation / arXiv link. 

This repository is a minimal extract of the development repository. It contains the simulation (data generation), training, and model-architecture code. It also contains one trained network per observing scenario and a ~10 MB sample of each dataset. Each model is ~25 MB in size, so hosting all of them online is not feasible at this time, but they are of course available on request. Likewise the full datasets are ~25 GB in size, which is why we host only small samples here, but the full versions are of course also available upon request. 

As described in the paper, the code contained in this repository was predominantly generated with Claude and ChatGPT LLMs, using our [previous (D)CNN paper](https://iopscience.iop.org/article/10.3847/1538-4357/ae61a8) (which was entirely human-written) as a starting point. For the sake of scientific transparency and for any interested readers, the history of how the methods were developed with the assistance of these LLM tools (the science goals and a round-by-round record of the LLM-assisted code implementation) is documented in [docs/llm_history/RESEARCH_HISTORY.md](docs/llm_history/RESEARCH_HISTORY.md). 

## Contents

| Path                                                                           | Contents                                                                                                                                                       |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`src/DCNN.jl`](src/DCNN.jl)                                                   | Shared network architecture (`DualHeadCNN`, `load_dual_head`), losses, training loop                                                                           |
| [`src/ad/`](src/ad)                                                            | AD transfer-function physics ([`ADtransfer.jl`](src/ad/ADtransfer.jl)) and data loader ([`load_rubin_data.jl`](src/ad/load_rubin_data.jl))                     |
| [`src/blr/`](src/blr)                                                          | BLR transfer maps, observing campaigns, forward model, tensor cache, model ([`blr_model.jl`](src/blr/blr_model.jl)) and losses                                 |
| [`src/shared/`](src/shared)                                                    | Driving-lightcurve generators and the flux-response forward model                                                                                              |
| [`mock_data_generation/ad/`](mock_data_generation/ad)                          | AD dataset generation: shards → merge → 1/3 yr trims → continuous-span resample → validation split                                                             |
| [`mock_data_generation/blr/`](mock_data_generation/blr)                        | BLR dataset generation (TF pool → hybrids → campaigns → tensor cache)                                                                                          |
| [`training/ad/`](training/ad), [`training/blr/`](training/blr)                 | Training entry points ([`train_rubin.jl`](training/ad/train_rubin.jl), [`train_blr.jl`](training/blr/train_blr.jl)) and the SLURM launchers used for the paper |
| [`models/`](models)                                                            | Best ensemble member per scenario + its training configuration (see below)                                                                                     |
| [`data/ad/samples/`](data/ad/samples), [`data/blr/samples/`](data/blr/samples) | ~10 MB held-out samples of every dataset (see below)                                                                                                           |
| [`DCBLR/`](DCBLR)                                                              | Diffuse-continuum BLR flux fraction (digitized from Korista & Goad 2019), used by the AD simulator                                                             |
| [`examples/`](examples)                                                        | Runnable prediction examples for AD and BLR                                                                                                                    |
| [`docs/llm_history/`](docs/llm_history)                                        | Research history (science goals and implementation ledgers) and the original records it links to                                                               |
| [`scripts/samples/`](scripts/samples)                                          | The scripts that drew the data samples (provenance; they need the full datasets)                                                                               |
| [`scripts/hpc/`](scripts/hpc)                                                  | Optional cluster environment setup sourced by the launchers (Python binding, Julia depot)                                                                      |

## Installation

The code is written primarily in Julia (tested with **Julia 1.12.1**). The [`Manifest.toml`](Manifest.toml) document pins every package and can be used to initialize Julia with the same packages and their versions used in our development, as shown in the snippet below: 

```bash
git clone <this repo> && cd <repo>
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The AD data loader loads PythonCall, and the observation step (not yet included) calls Python. [`CondaPkg.toml`](CondaPkg.toml) declares that Python environment (Python 3.11, numpy < 2, pandas, pyarrow, eztao, …). It is built automatically under `.CondaPkg/` the first time `PythonCall` loads, which needs an internet connection and takes a few minutes. All commands below assume you run them from the repository root with `--project=.`.

A CUDA GPU is used for training when one is available, which greatly speeds up inference, although of course examples can be ran on the CPU (each example here takes around 2 mins when ran on a standard laptop CPU thread compared with just a few seconds when run on even a small laptop GPU).

## Released models

Each paper ensemble contains 10–50 independently initialized members. The best member of each is released here, chosen by validation W1 (the 1-Wasserstein distance between predicted and true Ψ, in days, averaged over bands and validation objects) of the checkpoint that was saved (`model_final.jld2`).

| Scenario               | Directory (`models/…`)                                                                                                                                                                             | Member    | Val. W1 [d] | Ensemble median member [d] |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ----------- | -------------------------- |
| AD, DDF 10 yr          | [`ad/…_ddf_10yr_…_dual_aug_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_10yr_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange)           | 030 of 50 | 1.62        | 1.65                       |
| AD, DDF 3 yr           | [`ad/…_ddf_3yr_…_dual_aug_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_3yr_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange)             | 028 of 50 | 2.03        | 2.06                       |
| AD, DDF 1 yr           | [`ad/…_ddf_1yr_…_dual_aug_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_1yr_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange)             | 016 of 50 | 2.78        | 2.81                       |
| AD, DDF 1–10 yr (cont) | [`ad/…_ddf_cont_…_dual_aug_cont_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_cont_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_cont_fullrange) | 004 of 25 | 1.94        | 1.96                       |
| AD, WFD 10 yr          | [`ad/…_wfd_10yr_…_dual_aug_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_wfd_10yr_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange)           | 050 of 50 | 3.90        | 3.95                       |
| AD, WFD 1–10 yr (cont) | [`ad/…_wfd_cont_…_dual_aug_cont_fullrange/`](models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_wfd_cont_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_cont_fullrange) | 015 of 25 | 4.68        | 4.76                       |
| BLR                    | [`blr/models_nested1d_signed_hybrid25_v1/`](models/blr/models_nested1d_signed_hybrid25_v1)                                                                                                         | 004 of 10 | 4.82\*      | 4.89\*                     |

\*BLR: lag-direction W1 per velocity bin, weighted by the response in each bin. The BLR training script checkpoints on image NMSE, and this table reports the W1 of that checkpoint.

WFD 1 yr and 3 yr models are not released; their performance is too poor to be useful (see the paper). The results reported in the paper are ensemble means, which are more accurate than any single member and also come with an uncertainty estimate. If you would like full access to the entire ensembles please reach out and I am happy to send them to you, they are just too large to host on GitHub.

Each AD run directory holds `training_config.jld2`, the authoritative record of the architecture, data, and loss settings, and `member_NNN/` with `model_final.jld2` (weights) and `losses.jld2` (per-epoch train/validation loss and W1). The BLR member directory holds `model_final.jld2`, which carries its own architecture config, and `training_config.jld2` (training settings, histories, and split indices).

**Model input and output.**

- **AD.** Input: 12 channels on a 1-day grid of `nT` days (`nT` = 3653 for the 10 yr and cont models, 1096 for 3 yr, 366 for 1 yr). Channels 1–6 are the mean-subtracted *ugrizy* magnitudes, linearly interpolated between epochs. Channels 7–12 are 0/1 masks marking grid days within 0.5 d of an observation. Output: Ψ on 460 lags, τ = −30 … 199.5 d in 0.5 d steps, for the six bands, with all bands sharing one scale. The second head (optionally, and often poorly) outputs the driving lightcurve on the input grid.
- **BLR.** Input: 158 channels on a 3653-day grid (see [`src/blr/blr_common.jl`](src/blr/blr_common.jl)). Output: Ψ on 259 lags (τ = −8 … 250 d) × 51 velocity bins (−10,000 … 10,000 km/s).

## Data samples

Each sample is a stratified random draw of **held-out** objects, never used for training, from one paper dataset, sized to about 10 MB. Each `*_stats.txt` file compares the sample to its full held-out pool: class fractions, redshift, black-hole mass, mean delays, and (for cont) the observed span.

| File (`data/…`)                                                                                       | Objects | Drawn from                                                |
| ----------------------------------------------------------------------------------------------------- | ------- | --------------------------------------------------------- |
| [`ad/samples/ddf_1yr_va_validation_sample.jld2`](data/ad/samples/ddf_1yr_va_validation_sample.jld2)   | 67      | DDF 1 yr validation split (10,000)                        |
| [`ad/samples/ddf_3yr_va_validation_sample.jld2`](data/ad/samples/ddf_3yr_va_validation_sample.jld2)   | 41      | DDF 3 yr validation split                                 |
| [`ad/samples/ddf_10yr_va_validation_sample.jld2`](data/ad/samples/ddf_10yr_va_validation_sample.jld2) | 19      | DDF 10 yr validation split                                |
| [`ad/samples/ddf_cont_va_validation_sample.jld2`](data/ad/samples/ddf_cont_va_validation_sample.jld2) | 20      | DDF 1–10 yr (cont) validation split                       |
| [`ad/samples/wfd_10yr_va_validation_sample.jld2`](data/ad/samples/wfd_10yr_va_validation_sample.jld2) | 20      | WFD 10 yr validation split, reliable y band only (8,089)  |
| [`ad/samples/wfd_cont_va_validation_sample.jld2`](data/ad/samples/wfd_cont_va_validation_sample.jld2) | 21      | WFD 1–10 yr (cont) validation split, reliable y band only |
| [`blr/samples/blr_test_sample_crossed.jld2`](data/blr/samples/blr_test_sample_crossed.jld2)           | 35      | BLR test split (15,140)                                   |
| [`blr/samples/blr_test_sample_tensor_cache.h5`](data/blr/samples/blr_test_sample_tensor_cache.h5)     | 35      | The same campaigns, as model-ready tensors                |

- **Validation split.** It is the split every AD model was trained against: 20% of each 50,000-object dataset, chosen by `MersenneTwister(42 + 99)`. All AD datasets of one survey (DDF or WFD) share the same objects (1/3 yr files are time-trims of the 10 yr parent, and cont files resample its span). The samples are drawn with one seed and are **nested**: DDF 10 yr ⊂ 3 yr ⊂ 1 yr, DDF 10 yr ⊂ DDF cont, and WFD 10 yr ⊂ WFD cont. The same objects can therefore be compared across baselines. DDF and WFD are independent simulations.
- **Strata.** AD samples are stratified by TF class (50% Novikov–Thorne disk, 25% Gaussian, 25% exponential) × BLR diffuse-continuum contamination (~1/3). The BLR sample is stratified by TF subtype × campaign regime.
- **WFD y-band exclusion.** As described in the paper, ~18% of WFD objects took their per-band brightness from a survey template whose y band has fewer than 3 real detections or a median error > 0.2 mag, which resulted in their simulated y band becoming unphysically bright. These objects are excluded from the WFD samples ([`scripts/samples/make_ad_sample.jl --reliable_templates`](scripts/samples/make_ad_sample.jl)) published here, but note that they remain in the full datasets the models were trained on and were included in generating the performance plots in the paper for the WFD models. 
- **Format.** Each AD file is a JLD2 file with `times`, `λ_array`, `metadata/*` (generation settings plus `paper_sample_*` provenance), and `samples/<original id>/*`. Per-sample fields include the true `Ψ_AD` on `τ_tf`, `Ψ_contaminated` when BLR contamination is present, the per-band observations `rubin_<band>_{t,mag,err}`, the noiseless driving lightcurve `driving_mag`, and the physical parameters (`log_mass`, `redshift`, `spin`, `inclination`, `shape_type`, …). The BLR files use the generator's `blr_crossed_compact_v2` format and the tensor-cache schema in [`src/blr/load_blr_data.jl`](src/blr/load_blr_data.jl).

## A simple example: using (D)CNN2 to invert a lightcurve

The full, runnable versions are [`examples/predict_ad_sample.jl`](examples/predict_ad_sample.jl) and [`examples/predict_blr_sample.jl`](examples/predict_blr_sample.jl):

```bash
julia --project=. examples/predict_ad_sample.jl
julia --project=. examples/predict_blr_sample.jl
```

### Accretion disk

```julia
using Flux, JLD2, Statistics
include("src/DCNN.jl")                # architecture + load_dual_head
include("src/ad/load_rubin_data.jl")  # loadRubinData, build_obs_mask

run_dir = "models/ad/toy_models_mixed_ad50_gauss25_exp25_rubinparquet_50000_ddf_10yr_" *
          "trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_aug_fullrange"
cfg = load(joinpath(run_dir, "training_config.jld2"))

model = load_dual_head((cfg["nT"], cfg["nInputChannels"], 1);
    maxChannels=cfg["maxChannels"], dropout_rate=cfg["dropout_rate"],
    nOutputChannels=cfg["nOutputChannels"], nT_out=cfg["nT_out"], arch=cfg["arch"],
    fname=joinpath(run_dir, "member_030", "model_final.jld2"))
Flux.testmode!(model)

# Every object in the sample file, in sorted-ID order (trainFrac=1: nothing held out).
(X, Y, Ydrv), _ = loadRubinData("data/ad/samples/ddf_10yr_va_validation_sample.jld2";
    nT=cfg["nT"], t_max_days=cfg["t_max_days"], trainFrac=1.0, shuffle=false,
    use_drw=false, use_color=false,
    nT_out=cfg["nT_out"], nT_neg=cfg["nT_neg"], dt_out=cfg["dt_out"],
    y_scale=cfg["y_scale"], target_tf=Symbol(cfg["target_tf"]))

tf_out, drv_out = model(X[:, :, 1:4])
Ψ̂   = max.(primary_tf_output(tf_out), 0f0)   # 460 lags × 6 bands × 4 objects
drv = drv_out[:, 1, :]                        # predicted driving lightcurve [mag]
τ   = range(-cfg["nT_neg"] * cfg["dt_out"]; step=cfg["dt_out"], length=cfg["nT_out"])

mean_delay(ψ) = sum(τ .* ψ) / sum(ψ)
mean_delay(Ψ̂[:, 1, 1]), mean_delay(max.(Y[:, 1, 1], 0f0))   # u band: predicted, true
```

To invert your own photometry, build the same 12-channel input from per-band `(t, mag)` arrays. Times are in days from the start of the campaign, and each band is mean-subtracted and linearly interpolated onto the model's grid. This is the `lightcurves_to_input` helper in [`examples/predict_ad_sample.jl`](examples/predict_ad_sample.jl); the example checks that it reproduces `loadRubinData` exactly:

```julia
obs = [(t_u, mag_u), (t_g, mag_g), (t_r, mag_r), (t_i, mag_i), (t_z, mag_z), (t_y, mag_y)]
x = lightcurves_to_input(obs; nT=cfg["nT"], t_max_days=cfg["t_max_days"])
Ψ̂ = max.(primary_tf_output(model(x)[1]), 0f0)[:, :, 1]   # 460 × 6
```

Use the 10 yr models for ~10-year baselines, the 1/3 yr DDF models for those exact baselines, and the cont models for any baseline between 1 and 10 years. For the cont models, pass `span_days` so the input is zeroed after the campaign ends, as it was in training.

### Broad-line region

```julia
using Flux, HDF5, JLD2
include("src/blr/blr_common.jl"); include("src/blr/blr_campaigns.jl")
include("src/blr/load_blr_data.jl"); include("src/blr/blr_model.jl")
using .BLRCommon, .BLRData, .BLRModel

model, _ = load_blr_model("models/blr/models_nested1d_signed_hybrid25_v1/member_004/model_final.jld2")
Flux.testmode!(model)

cache = "data/blr/samples/blr_test_sample_tensor_cache.h5"
X, Y, Ydrv = load_batch(cache, split_indices(cache, :test)[1:4])
tf_out, drv_out = model(X)                # both heads; predict_blr_tf(model, X) returns the map alone
Ψ̂   = max.(tf_out, 0f0)                   # 259 lags × 51 velocities × 4 campaigns
drv = drv_out[:, 1, :]                    # predicted driving lightcurve on the 3653-day grid
τ, v = lag_grid(), velocity_grid()
```

As in the AD case, the second head returns the driving lightcurve. Its target in `Ydrv[:, 1, :]` is mean-subtracted inside the campaign window and zero outside it (`Ydrv[:, 2, :]` marks the window), so compare predictions only inside the window; the example does this and finds correlations of 0.94–0.99.

`observation_to_tensors` (in [`src/blr/load_blr_data.jl`](src/blr/load_blr_data.jl)) builds the 158-channel input from raw spectral and continuum epochs. The spectra must be continuum-subtracted and binned onto `velocity_grid()`. See [`examples/predict_blr_sample.jl`](examples/predict_blr_sample.jl).

## Reproducing the datasets

While the full datasets are too large to host here, they are of course available on request. If you would like to (statistically) reproduce the training datasets used in the paper for your own uses, the following recipes were recorded when the paper datasets were made and can be used again to generate larger datasets than the small sample ones hosted here. Outputs go under `DCNN2_SCRATCH`, which defaults to a git-ignored `scratch/` folder in the repository, set it (or `SCRATCH_ROOT` for AD, or the BLR work directory) to write elsewhere. 

### AD

```bash
# 1. 10 yr parent dataset (50 shards in parallel, merged), plus 3 yr and 1 yr time-trims.
#    WFD used VARIABILITY_SCALE=0.51; DDF used 0.53. Set the mean-magnitude template directory first (see below).
SCRATCH_ROOT=/my/output DATA_VERSION=va TOTAL_SAMPLES=50000 N_SHARDS=50 SEED=42 \
GEN_THREADS=1 LATENT_STEPS_PER_DAY=24 VARIABILITY_SCALE=0.53 KEEP_SHARDS=1 \
    bash mock_data_generation/ad/run_generate_profile_datasets.sh DDF

# 2. Continuous 1–10 yr dataset (one span per object, drawn from U(1, 10) yr).
julia --project=. mock_data_generation/ad/resample_rubin_dataset_lengths.jl \
    PARENT_10yr_va.jld2 OUT_cont_va.jld2 --min_years 1.0 --max_years 10.0 --seed 42 --n_siblings 1

# 3. (Optional) Extract the 20% validation split for evaluation.
julia --project=. mock_data_generation/ad/subset_test_split.jl IN.jld2 OUT_test.jld2 --seed 42 --train_frac 0.8
```

The AD launcher uses the included [Rubin observation pipeline](src/ad/lsst_pipeline.py) and the full cadence tables used for the paper. We thank Weixiang Yu for providing the WFD cadence table and approving the release.

| Survey | Cadence table | Override for a custom table |
| --- | --- | --- |
| Wide-Fast-Deep (WFD) | [`lsst_cadence.parquet`](data/reference/fromWeixiang/lsst_cadence.parquet) | `DCNN2_WFD_CADENCE_PATH` |
| Deep Drilling Fields (DDF) | [`lsst_cadence_ddf.parquet`](data/reference/fromWeixiang/lsst_cadence_ddf.parquet) | `DCNN2_DDF_CADENCE_PATH` |

Each table supplies the visit times, passbands, and per-visit 5σ depths used to sample the dense lightcurves and simulate measurement noise and detection limits. Custom tables need the columns `loc_idx`, `observationStartMJD`, `fiveSigmaDepth`, and `filter`.

The cadence files supply the observing schedule and depth. The generator also needs **mean-magnitude templates** from the companion Rubin/LSST AGN lightcurve challenge. Contact the corresponding author for the original 10-year template inputs used in the paper, and point `DCNN2_DDF_TEMPLATE_DIR` or `DCNN2_WFD_TEMPLATE_DIR` at the corresponding directory before running the launcher. The launcher defaults to `data/reference/challenge/DDF/DDF_10year` or `data/reference/challenge/WFD/WFD_10year`. The templates are unnecessary for inference with the released samples, which already contain the degraded photometry.

For new simulations, you can supply your own magnitude catalogue. The loader expects six files per object, named `lc_<NNNNN>_<band>band.txt` for the `ugrizy` bands, with whitespace-separated `time mag mag_err` columns. It uses the mean of the magnitude column, so one row per band suffices. WFD draws catalogue entries independently of cadence. DDF uses position `loc_idx + 1` in the sorted complete catalogue when available. Preserve the original zero-padded template order to reproduce the paper's DDF brightness–cadence pairing.

### BLR

```bash
# Dry-run prints every stage (TF pool → split-safe hybrids → campaigns → tensor cache).
bash mock_data_generation/blr/launch_blr_100k_generation.sh /my/output/blr_100k_signed_hybrid25_v1 1 --dry-run
```

The BLR transfer maps use `BroadLineRegions.jl` (registered, pinned at 0.4.0), and no external inputs are needed. 

## Training

The settings each released AD model was trained with are stored in its `training_config.jld2`, and should be followed over the script defaults if you want to reproduce the training runs exactly. The command below reproduces the released 10 yr DDF/WFD and cont configuration. The 1 yr and 3 yr models add `--nT 366 --t_max_days 365.25` and `--nT 1096 --t_max_days 1095.75`, respectively. It runs on any Rubin-format file, including the samples:

```bash
julia --project=. training/ad/train_rubin.jl DATA.jld2 NEW_MODEL_DIR/ \
    --no_drw --no_color --n_augment 1 --nT_out 460 --nT_neg 60 --dt_out 0.5 \
    --y_scale 50 --moment_mean 0.35 --weight_decay 1e-4 --aug_noise_frac 0.05 \
    --epochs 100 --batch_size 64 --max_channels 32 --n_ensemble 1
```

A member's weight initialization, batch order, and augmentation noise are seeded by its index alone. `--member_start 30 --n_ensemble 30` therefore retrains member 030, while `--seed` changes only the train/validation split. The paper runs were submitted with the SLURM wrapper [`training/ad/run_train_profile_year.sh <WFD|DDF> <1|3|10|cont> --data_version va --model_version aug [flags]`](training/ad/run_train_profile_year.sh). Its built-in defaults differ from the released configuration, so pass the flags above explicitly.

BLR training needs the full tensor cache, because the shipped sample contains only test-split campaigns. The production recipe is replicated by:

```bash
BLR_100K_WORKDIR=/my/output/blr_100k_signed_hybrid25_v1 \
    bash training/blr/run_train_blr_100k.sh --dry-run --task-id 1
```

Note that this is an HPC task if using the full datasets, as loading the full 100k BLR training and validation splits needs ~189 GiB of RAM.

## Notes and known issues

- **Keep the pinned Flux.** Flux 0.16.12 changed how `SamePad` splits odd padding. The architecture now pads explicitly (`legacy_same_pad`), and `load_dual_head` / `load_blr_model` raise an error if a model would load with shifted convolutions. But it is still safer to use the pinned [`Manifest.toml`](Manifest.toml) anyways :) 
- **DRW gap filling is retired.** The released models use linear interpolation (`--no_drw`, `use_drw=false`). `preprocess_drw.py` is therefore not included, and `--drw_cache` should not be used. See the LLM history documentation for the reasoning behind this if curious. It is still maintained as an option in the code as future experiments may go back to using it.
- **Running on a cluster.** The SLURM wrappers request only generic resources (nodes, CPUs, one GPU, memory, time) and write logs to the submission directory, which you will need to modify if you run on your own HPC resources you have access to. Every launcher also sources [`scripts/hpc/cluster_env.sh`](scripts/hpc/cluster_env.sh), which by default only instantiates the Julia environment once. To use your own conda environment instead of the CondaPkg-built one, activate it and set `DCNN2_USE_SYSTEM_PYTHON=1`, and set `DCNN2_JULIA_DEPOT` to keep the Julia depot on a larger filesystem.

## Citation and license

TO-DO: BibTeX entry for the paper. TO-DO: license.
