# MAGE (arXiv 2611.09928): reproduction report

Date: 2026-11-27. Six runs on Modal (A10G), each 4 validation folds x 50 epochs, about 3.7 GPU-hours
(plus about 5 GPU-hours lost to a cancelled batch; see "Corrections").

## Proposed verdict

**Partly reproduced; the comparison half of the claim is untested.**

- **Absolute level: close.** Frozen MAGE with the released checkpoint reaches 60.2 ± 2.3%
  balanced accuracy (kappa 47.0) over three seeds; two seeds give 61.2 and 61.8, one gives 57.6.
  The hackathon claim says 62.31 ± 0.63 (kappa 49.78); the current arXiv version (v2, Table 1)
  says 62.69 ± 3.59. The claim's floor ("falls below ~60%") is met on average, not on every seed.
- **MAGE vs CSBrain (the claim's main comparison): not run.** CSBrain has not been set up under
  this protocol, so "beats the best baseline by ~2 points" is neither supported nor refuted here.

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

- CSBrain (and the other baselines) on the same folds: needed for the claim's comparison.
- Preprocessing with all 109 subjects.
- Asking the authors for the PhysioNet-MI launcher and which table row the claim refers to.
