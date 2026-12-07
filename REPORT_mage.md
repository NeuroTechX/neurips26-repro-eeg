# MAGE (arXiv 2611.09928): reproduction report

Date: 2026-11-27, CSBrain arm added 2026-12-07 (about 8.6 further GPU-hours, of which 7.3 for the
fine-tuning anchor). Six MAGE runs on Modal (A10G), each 4 validation folds x 50 epochs, about 3.7 GPU-hours
(plus about 5 GPU-hours lost to a cancelled batch; see "Corrections").

## Proposed verdict

**Partly reproduced. The size of MAGE's lead over CSBrain depends entirely on whether CSBrain is
frozen or fine-tuned, and the paper does not say which it was.**

- **Absolute level: close.** Frozen MAGE with the released checkpoint reaches 60.2 ± 2.3%
  balanced accuracy (kappa 47.0) over three seeds; two seeds give 61.2 and 61.8, one gives 57.6.
  The hackathon claim says 62.31 ± 0.63 (kappa 49.78); the current arXiv version (v2, Table 1)
  says 62.69 ± 3.59. The claim's floor ("falls below ~60%") is met on average, not on every seed.
- **MAGE vs frozen CSBrain: MAGE is ahead by about 10 points**, in every seed (60.2 against
  49.9 to 50.3 with CSBrain's own head). The claim's direction holds; its 2.3-point gap does not.
- **MAGE vs fully fine-tuned CSBrain: +0.6 points**, inside the seed spread (60.2 ± 2.3 against
  59.6 ± 2.6; MAGE ahead in 2 of 3 seeds). By the claim's own criterion (a lead of more than
  about 1 point) this is not met.
- Our fine-tuned CSBrain (59.6) matches the paper's CSBrain figure (59.96 in the claim, 60.62 in
  arXiv v2); our frozen CSBrain (50) does not. The paper's "frozen encoders" comparison therefore
  looks like frozen MAGE against a fine-tuned CSBrain. This is an inference from the numbers: the
  MAGE repository has no baseline code, and the CSBrain arm here is our reconstruction.

## What was run

- `github.com/kietdoan/MAGE` at `1dbbd53`, with `ckpts/mage.ckpt` from the repository, encoder
  frozen (605K frozen parameters, 118K trainable: channel projection, aggregator and heads).
- Data: PhysioNet eegmmidb 1.0.0 through the upstream `prepare_physiomi.py` at 200 Hz:
  8,013 trials, 64 channels x 800 samples, 4 classes.
- Protocol as coded upstream (`run_physiomi_kfold`): subjects are shuffled with the run seed into
  5 folds; fold 4 is the test set (17 subjects); each of the other 4 folds is the validation set
  once; the best epoch by validation kappa is tested.
- **The training command is reconstructed.** The repository ships launchers for FACED and
  Sleep-EDFx only. We took `train_faced_multi_scale.sh` and changed only the task, the data path,
  `--in_chans 64` and `--seq_len 800`. The paper's PhysioNet-MI hyperparameters are not published.

## Results

Mean over the 4 validation folds of each seed; test balanced accuracy / Cohen's kappa, in %.

| seed (sets the subject folds) | released checkpoint: B-ACC / kappa | random-init encoder: B-ACC / kappa | difference in B-ACC |
|---|---|---|---|
| 100 | 61.19 / 48.28 (fold sd 0.30) | 57.00 / 42.70 (fold sd 0.81) | +4.19 |
| 101 | 61.84 / 49.13 (fold sd 0.57) | 57.17 / 42.93 (fold sd 1.48) | +4.67 |
| 102 | 57.59 / 43.47 (fold sd 0.82) | 53.89 / 38.56 (fold sd 0.64) | +3.69 |
| mean ± sd over seeds | 60.21 ± 2.29 / 46.96 | 56.02 ± 1.85 / 41.40 | +4.18 |

## CSBrain on the same folds (added 2026-12-07)

The MAGE repository has no code for any baseline, so this arm is ours (`modal_apps/csbrain.py`).

- Code and weights: `github.com/yuchen2199/CSBrain` at `185aee5` and its released `CSBrain.pth`
  (sha256 `cfcdf9dc…`, from the Google Drive link in its README). All 295 tensors load; the encoder
  has 8.90M parameters, the figure the paper gives.
- Data: the same 89 subjects and 8,013 epochs as the MAGE runs, with identical keys and labels,
  in microvolts / 100 as CSBrain's loader expects. After z-scoring, the signals correlate with
  MAGE's LMDB at 1.000 (83 epochs checked). MAGE's own LMDB is z-scored, which removes the
  amplitude CSBrain was pretrained on.
- Folds: built with MAGE's fold functions at the pinned commit, same seeds, test fold 4, four
  validation folds, best epoch by validation kappa. Test subjects are the same as in the MAGE runs.
- Frozen encoder in eval mode, features computed once, heads trained for 50 epochs. Heads:
  CSBrain's 3-layer MLP with its released settings (lr 5e-5), the same at 5x the learning rate,
  and a linear probe on patch-averaged features; "std" = inputs standardised with training-set
  statistics.
- The released PhysioNet wrapper crashes: FT7/FT8 are in the temporal region in one list and the
  frontal region in another (upstream issue #2, unanswered). Both readings were run.
- Anchor: full fine-tuning with the released PhysioNet settings on the same folds.

Test balanced accuracy / kappa in %, mean over the four validation folds of each seed:

| CSBrain encoder (frozen) | head | seed 100 | seed 101 | seed 102 | mean B-ACC ± sd over seeds |
|---|---|---|---|---|---|
| released checkpoint, FT7/FT8 frontal | linear | 42.32 / 23.11 | 45.39 / 27.22 | 42.62 / 23.52 | 43.44 ± 1.69 |
| released checkpoint, FT7/FT8 frontal | linear_std | 41.70 / 22.30 | 44.67 / 26.27 | 41.96 / 22.64 | 42.78 ± 1.65 |
| released checkpoint, FT7/FT8 frontal | mlp_lr2.5e-4 | 49.14 / 32.20 | 51.48 / 35.35 | 46.51 / 28.75 | 49.04 ± 2.48 |
| released checkpoint, FT7/FT8 frontal | mlp_released | 49.57 / 32.82 | 52.35 / 36.49 | 47.83 / 30.48 | 49.92 ± 2.28 |
| released checkpoint, FT7/FT8 frontal | mlp_released_std | 48.06 / 30.78 | 50.52 / 34.06 | 46.07 / 28.13 | 48.22 ± 2.23 |
| released checkpoint, FT7/FT8 temporal | linear | 44.60 / 26.18 | 47.29 / 29.76 | 42.82 / 23.79 | 44.90 ± 2.25 |
| released checkpoint, FT7/FT8 temporal | linear_std | 44.21 / 25.66 | 46.85 / 29.16 | 42.52 / 23.38 | 44.52 ± 2.18 |
| released checkpoint, FT7/FT8 temporal | mlp_lr2.5e-4 | 49.44 / 32.61 | 51.20 / 34.99 | 47.24 / 29.70 | 49.29 ± 1.98 |
| released checkpoint, FT7/FT8 temporal | mlp_released | 50.56 / 34.12 | 52.01 / 36.07 | 48.29 / 31.08 | 50.29 ± 1.88 |
| released checkpoint, FT7/FT8 temporal | mlp_released_std | 49.10 / 32.17 | 50.71 / 34.31 | 46.06 / 28.13 | 48.62 ± 2.36 |
| random weights | linear | 44.46 / 25.97 | 44.33 / 25.81 | 42.59 / 23.48 | 43.80 ± 1.04 |
| random weights | linear_std | 44.76 / 26.37 | 45.93 / 27.94 | 42.96 / 23.97 | 44.55 ± 1.50 |
| random weights | mlp_lr2.5e-4 | 25.00 / 0.00 | 25.00 / 0.00 | 24.92 / -0.11 | 24.97 ± 0.05 |
| random weights | mlp_released | 29.59 / 6.13 | 27.21 / 2.95 | 28.38 / 4.52 | 28.39 ± 1.19 |
| random weights | mlp_released_std | 46.34 / 28.46 | 47.96 / 30.63 | 45.46 / 27.30 | 46.58 ± 1.27 |
| released checkpoint, FULLY FINE-TUNED (anchor) | full_finetune | 61.56 / 48.78 | 60.56 / 47.41 | 56.74 / 42.34 | 59.62 ± 2.55 |

For comparison, frozen MAGE on the same test subjects: 61.19, 61.84 and 57.59 (mean 60.21);
random-weight MAGE: 56.02.

1. **Frozen CSBrain reaches about 50%**, 10 points below frozen MAGE and 10 below the paper's
   CSBrain figure. The FT7/FT8 reading changes it by under half a point with the MLP head.
2. **Fully fine-tuned CSBrain reaches 59.6 ± 2.6%**, which is the paper's CSBrain figure and is
   level with frozen MAGE (differences per seed: MAGE −0.4, +1.3, +0.9).
3. **Frozen, CSBrain's pretraining adds little here.** With the standardised MLP head the released
   checkpoint gives 48.2 to 48.6% and random weights 46.6%. Without standardisation the
   random-weight encoder fails for a scaling reason (its outputs are several thousand times
   larger), so those rows are not a fair control. A random-weight, frozen MAGE (56.0%) is 6
   points above a pretrained, frozen CSBrain.
4. MAGE's 118K trainable parameters match a fully fine-tuned 8.9M-parameter CSBrain with a
   41M-parameter head on this task. That part of the paper's message is supported.

Limits: three seeds; the heads and learning rates for frozen CSBrain are our choices, and a
better probe may exist; the MLP head at MAGE's head learning rate (1e-3) stayed at chance in a
2-epoch test and was not run; CSBrain's own split (which uses all 109 subjects) was not run, so
its reported 63.7% was not checked.

## Findings

1. **A random-initialised, frozen MAGE encoder reaches 56.0%.** Pretraining adds 4.2 points
   (3.7 to 4.7 in every seed). For scale, the paper's Table 1 (v2) lists BIOT at 55.0, EEGPT at
   53.8 and CBraMod at 52.2 on this task: an untrained 0.6M-parameter encoder with a trained head
   is in the range of published pretrained baselines. The paper reports no random-init control.
2. **The released preprocessing uses 89 of the 109 subjects.** `prepare_physiomi.py` takes
   `files[:70]` and `files[90:109]`; S071 to S090 never enter the database. The paper describes
   109 subjects.
3. **The seed changes the test subjects.** Folds are built from the run seed, so "seeds" differ in
   who is tested. The spread across our seeds (57.6 to 61.8) is mostly that: within a seed the
   four validation folds agree to within 0.3 to 0.8 points. A ± of 0.63 (the hackathon claim)
   matches a within-seed fold spread; a ± of 3.59 (arXiv v2) matches a spread across test sets.
   Comparisons between models are only meaningful on identical folds.
4. **The claim's numbers are not in the current paper.** 62.31 ± 0.63 / 49.78 ± 0.83 do not
   appear in arXiv v2, whose Table 1 gives MAGE 62.69 ± 3.59 and "MAGE-froz" 64.08 ± 3.51, and
   CSBrain 60.62 ± 3.14. Which row is the frozen-encoder result of the claim is unclear.
5. **The code rotates 4 validation folds, not 5.** The claim describes 5 runs.

## Deviations

- Python 3.10 instead of the pinned 3.9 (Modal no longer builds 3.9); library versions as pinned
  in `environment.yml`, torch 2.1.2 with CUDA 11.8.
- Reconstructed command, as above. Neither repository states a licence; nothing of theirs is
  redistributed here.

## Corrections to our own runs

The first batch was cancelled by our own check: it compared the recorded `load_pretrained` value
with "1" where upstream writes "True". One run had finished and was recovered from the Volume
(`collected_after_the_fact` in its metrics); the other five were deleted and rerun from scratch.

## Not done

- The other baselines of the paper's table on the same folds.
- Asking the authors whether the CSBrain baseline was frozen or fine-tuned.
- Preprocessing with all 109 subjects.
- Asking the authors for the PhysioNet-MI launcher and which table row the claim refers to.
