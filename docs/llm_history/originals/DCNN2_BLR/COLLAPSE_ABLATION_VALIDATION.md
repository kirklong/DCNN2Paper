# BLR Mean-Collapse Repair: Validation Ablations

This comparison uses only the locked 288-row validation split from
`tensor_cache_2048.h5` (SHA-256
`248888f11f69458865718713c3941034f36b739a2fedd7b17e4cfbea82a7ae04`). The
physical split, seed 42, member initialization seed 7919, batch size 8, batch shuffle,
`max_channels=16`, and 20-epoch budget match the T09 baseline. Held-out test predictions
were not generated.

## Results

| variant | output head | loss change | W1 (d) | improvement over mean | centroid correlation | variance ratio | contrast MSE | modes for 90% variance |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline | rank-12 | none | 17.2707 | 44.99% | 0.7632 | 0.0867 | 1.0137 | 4 |
| loss-only | rank-12 | moment scale 0.02, contrast 2, variance floor 5 | 12.8478 | 59.08% | 0.8544 | 0.1261 | 0.9399 | 5 |
| head-only | local 2D, 8 features | none | 12.9533 | 58.74% | 0.8567 | 0.2449 | 0.9603 | 7 |
| combined | local 2D, 8 features | moment scale 0.02, contrast 2, variance floor 5 | **11.7830** | **62.47%** | **0.8598** | 0.2307 | **0.8423** | 5 |
| combined-long60 | local 2D, 8 features | combined loss; 60 epochs | **9.6539** | **69.25%** | **0.9049** | **0.2852** | **0.7559** | 7 |
| combined-covfloor60 | local 2D, 8 features | long60 plus covariance floor 2 | 10.1433 | 67.69% | 0.9021 | **0.3324** | 0.7646 | 7 |

All three repairs pass the preregistered W1-improvement and centroid-correlation gates.
None passes the required prediction/target variance ratio above 0.3, so no configuration
is promoted and the held-out test split remains untouched.

The one-factor results support both original diagnoses. Reducing moment dominance and
adding sample-centered correspondence improves W1 and centroid recovery. Replacing the
shared velocity basis with a local 2D head nearly triples the baseline variance ratio and
increases the effective prediction spectrum from four to seven modes. Their combination
has the best W1 and centered-contrast MSE, but does not add their diversity gains: its
variance ratio is 0.2307 and its spectrum returns to five modes.

At the combined checkpoint, the variance-floor term contributes only 0.0618 to a 6.9486
TF objective, compared with 2.3680 from contrast, 2.3566 from W1, and 2.1370 from the two
scaled moment terms. The next controlled experiments should therefore first measure the
training-versus-validation variance ratio and then test either a stronger/adaptive
correspondence-aware variance constraint or additional local-head capacity. Merely adding
unmatched output variance is not an acceptable repair.

## Is dataset size the limiting factor?

The 1,424 training rows contain only 267 independent physical transfer functions; each
map has four to six cadence/noise realizations (median six). Validation contains 54
independent maps in 288 rows. Dataset scaling is therefore a meaningful future lever only
if it adds new physical maps rather than additional observing realizations of the same
maps.

However, train-split diagnostics show essentially no train-validation diversity gap:

| checkpoint | split | W1 (d) | centroid correlation | variance ratio | modes for 90% variance | target modes |
|---|---|---:|---:|---:|---:|---:|
| head-only | train | 12.7832 | 0.8865 | 0.2413 | 8 | 50 |
| head-only | validation | 12.9533 | 0.8567 | 0.2449 | 7 | 17 |
| combined | train | 11.7065 | 0.8827 | 0.2228 | 5 | 50 |
| combined | validation | 11.7830 | 0.8598 | 0.2307 | 5 | 17 |

The model under-represents diversity even on the maps used to optimize it. This argues
against training-set size being the primary current bottleneck: adding more maps will not
by itself make the present model fit its existing training diversity. The best combined
checkpoint also occurs at the final allowed epoch while its loss is still falling, so
objective/optimization duration and output capacity should be tested before an expensive
data-scale sweep. Once the model can clear the diversity floor on its training set, a
controlled curve in the number of independent physical maps—not raw observation rows—will
be needed to measure the benefit of more data.

## Reproduction and artifacts

The validation-only runner is:

```bash
julia --project=. DCNN2_BLR/run_blr_collapse_ablation.jl \
  DCNN2_BLR/artifacts/blr_pilot_v1/tensor_cache_2048.h5 \
  DCNN2_BLR/artifacts/blr_collapse_v1 \
  DCNN2_BLR/artifacts/blr_pilot_v1/models/member_001/model_final.jld2 \
  loss_only head_only

julia --project=. DCNN2_BLR/run_blr_collapse_ablation.jl \
  DCNN2_BLR/artifacts/blr_pilot_v1/tensor_cache_2048.h5 \
  DCNN2_BLR/artifacts/blr_collapse_v1 \
  DCNN2_BLR/artifacts/blr_pilot_v1/models/member_001/model_final.jld2 \
  combined
```

All generated artifacts are ignored by Git under
`DCNN2_BLR/artifacts/blr_collapse_v1/`. The consolidated report is 2,022 bytes with
SHA-256 `ab403f1dce15fd3c92c879c049e26b1636a972e2e229c2b41d49d001705d6c0e`;
the JLD2 summary is 36,274 bytes with SHA-256
`52a9a10bb6c9c11b4f139277b2ebbf5c9a75b5f855626d30b5f182283e5d5089`.
The final model hashes are:

- loss-only: `5e408b8fd8d4fd0aaa6d04effb30a8b8c8bbffd2237a47e2dc5bf7296bbe5116`
  (6,288,235 bytes; 703.5 s training; best epoch 20);
- head-only: `72b0abd8dd6452cd7c8edb167f79001fc5cdc31a2c3612e6389ea71592724864`
  (6,260,972 bytes; 631.7 s training; best epoch 18);
- combined: `991ac1cae600b17b4680fa8e5700ba6ec0653efd5249925c56511ca58b978958`
  (6,260,972 bytes; 502.1 s training; best epoch 20).

Every artifact records code commit
`11ceb09aba2f950fce3717759ac4af4c417884c7`.

Additional train diagnostics are ignored under each variant's `train_diagnostic/`
directory. The head-only Markdown/JLD2 hashes are
`cf8a5b32ee38e9b1ba929850ff3d0772191d3bb148e0dc47dbb4b6a4f797192c` and
`6b3ac7ad0fc8eae4312b4315f088d75c7e54debf1b586192f231be3a4181945a`;
the combined hashes are
`d1045b404335e8d0a344299d3b9bdbe85fc7ffe60624fabe6389185c06b025ba` and
`53a3797489ee9b355bed75b4c1063bdf95e4629e28fca73afc78e7d08563c5e4`.

## Phase 3 duration ablation

The unchanged combined configuration was trained from the original seed for up to 60
epochs. Its first-20 best validation W1 was 11.8688 d versus 11.7830 d in the original
run, reproducing the scientific result to 0.7% despite a visibly noisy, non-bitwise CUDA
trajectory. The run completed all 60 epochs and selected epoch 58 at W1 9.6539 d.

Duration improves every primary validation metric: centroid correlation reaches 0.9049,
variance ratio rises from 0.2307 to 0.2852, centered-contrast MSE falls from 0.8423 to
0.7559, and seven modes now contain 90% of prediction variance. It nevertheless fails the
strict >0.3 variance gate. The train-split ratio is 0.2796 with W1 8.6085 d and centroid
correlation 0.9574, so the remaining deficit is still training underfit rather than a
generalization gap. At the selected checkpoint the squared variance-floor term contributes
only 0.0387 to the train objective, justifying the stronger-constraint T16 experiment.

The ignored T15 model is 6,260,972 bytes with SHA-256
`37e600a758ffaaf6a7c2a234dd437dd218d4bfe84b194cf072bf5438cb445d81`;
training took 1,774.1 s. The validation diagnostic Markdown/JLD2 hashes are
`b698e48ca5575e726a830067d5b731a60f15416980c7c238d8069b3463e0825e` and
`ec01a174a111089d6742fcab9d573949cf5117a91f4d8ddae411f5a09fcd43a4`.
The train diagnostic hashes are
`66bb4c9c41fc5e771def2e08d3e14241eb15a30dc1f60ce4b85d3c972714f0d1`
and `157b29b102f305f2ebb543e429ca0e66158648ba65589ed8aba372c150d02015`.
After T15, the consolidated report is 2,373 bytes with SHA-256
`f8a33e7959276a44a99158323559547d1de14ac7f75efb72ad98fdad137d3c03`;
the 48,823-byte JLD2 summary has SHA-256
`f29dd3ef37ee3d56630c15924847e8d3f7b4ae0d6ba214b50340b1e569f8f80e`.

## Phase 3 correspondence-aware constraint

T16 adds a linear floor on target-normalized batch covariance with weight 2 and floor
ratio 0.5. Because the statistic is covariance of centered prediction and target maps,
uncorrelated or anticorrelated prediction variance cannot satisfy it. All preceding
combined-loss settings and the 60-epoch budget are unchanged.

The selected epoch-51 checkpoint is the first model to pass every locked validation gate:
W1 10.1433 d (67.69% better than the validation mean target), centroid correlation 0.9021,
and prediction/target variance ratio 0.3324. Centered-contrast MSE remains good at 0.7646,
and seven modes contain 90% of prediction variance. Train metrics are W1 9.0124 d,
correlation 0.9435, and variance ratio 0.3358, again showing essentially no split gap. The
covariance-floor term contributes 0.4924 of the 5.3958 train objective, enough to affect
aligned amplitude without dominating W1, contrast, or moment recovery.

The ignored T16 model is 6,260,972 bytes with SHA-256
`5798e4df42eec76c6b110cca0565b2cfe3c1645fc199330a8e7c5ef7614fa0de`;
training took 2,124.7 s. Validation Markdown/JLD2 hashes are
`5879d0768745c6aacda7e6678cb5bede57bcf29d12c61211976c8a6705d2918e` and
`bb890012577b5a5d27abc5f819924398cdd32e5fea615974f9349ca249f5e561`;
train Markdown/JLD2 hashes are
`0e2daaf81d18f747141b3e2850633dff4b7f5c444fa91f1372aebbbf7f7807e4` and
`772961ec35d32ce5e8b18b3082233f363834593de9eaa5d1f27247b9f9736c28`.
After T16, the consolidated report is 2,761 bytes with SHA-256
`e132955ec5d30b1911fefae4116a9940949adffb1468058e2b0b8005053aeef2`;
the 65,787-byte JLD2 summary has SHA-256
`188fb0b952ddac5592afed1c294be50816be04f738ad8935012dd624622ceec5`.

## One-time held-out result

The frozen T16 checkpoint was evaluated once on the 336 held-out rows. Test W1 is 11.8421
d (61.42% better than the mean target), centroid correlation is 0.8805, and variance ratio
is 0.2975. The repair improves the original T09 W1 by 27.2% and nearly triples its 0.1007
variance ratio, but the locked >0.3 test gate fails by 0.0025. No threshold reinterpretation,
hyperparameter tuning, or repeat test evaluation is allowed. Paper-facing results and
artifact hashes are recorded in `RESULTS_SYNTHETIC_PILOT_V1.md`.

## Phase 4 independent-map scaling and fresh test

A fresh seed-314159 dataset was generated with 768 physical maps and 4,096 generic
dense-daily/seasonal-weekly observations. Nested caches expose either 267 or 534 training
maps while sharing identical 111-map validation and 123-map test partitions. Exact tensor
equality was verified across all 1,248 held-out rows before training.

The frozen T16 objective and architecture were trained without modification on both
conditions. The 267-map control selected epoch 37 at validation W1 10.2661 d, centroid
correlation 0.9183, and variance ratio 0.3962. The 534-map run selected epoch 56 at W1
8.4592 d, correlation 0.9305, and variance ratio 0.4729. Doubling independent maps lowers
W1 by 17.60% and raises variance ratio by 0.0767, clearing both preregistered material-gain
thresholds. Full train/validation variance ratios are 0.4714/0.4729.

The frozen full-data checkpoint was then evaluated exactly once on the 654 fresh held-out
rows. Test W1 is 9.2246 d versus 30.7608 d for the training-mean target (70.01%
improvement), centroid correlation is 0.9204, and variance ratio is 0.4688. All three
locked gates pass. The fresh test split is now retired, the synthetic mean-collapse
stop-ship issue is resolved, and larger production scaling is unblocked. Exact artifacts
and hashes are recorded in `RESULTS_SYNTHETIC_PILOT_V1.md` and
`CURRENT_PLAN_AND_PROGRESS.md`.
