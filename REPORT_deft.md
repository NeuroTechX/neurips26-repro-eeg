# DEFT (arXiv 2610.14497): first reproduction pass

Status: **preliminary, no verdict yet** (2026-11-26). Twelve runs done; three open questions
below have to be settled before a verdict is submitted.

## What was run

- Upstream code `github.com/wythedee/DEFT` at `875b95f`, run unmodified on Modal (A10G, torch 2.5.1).
  `CBraMod/scripts/train_main.sh` with `MODE=baseline` (the Generic Adapter) and `MODE=deft`,
  seeds 0-2, 20 epochs, best epoch chosen on validation. The only launcher edit: its dataset list
  was cut to one dataset per run.
- Backbone: the public CBraMod checkpoint (`hf.co/weighting666/CBraMod`, Apache-2.0).
- Data prepared by the upstream preprocessing scripts. Splits match the paper's table exactly:
  BCIC-IV-2a 2784/1152/1152 samples (5/2/2 subjects, test A08-A09), shape (22,4,200);
  MentalArith 1247/240/220 (26/5/5 people), shape (20,5,200). No person is in two splits.

## Results (test balanced accuracy at the validation-selected epoch)

| dataset | arm | ours, mean ± sd (3 seeds) | per seed | paper |
|---|---|---|---|---|
| BCIC-IV-2a | DEFT | 0.4031 ± 0.0135 | 0.4184, 0.3976, 0.3932 | 0.5579 ± 0.0310 |
| BCIC-IV-2a | Generic Adapter | 0.4308 ± 0.0377 | 0.3906, 0.4653, 0.4366 | 0.4806 ± 0.0403 |
| MentalArith | DEFT | 0.6497 ± 0.0085 | 0.6594, 0.6438, 0.6458 | 0.7292 ± 0.0059 |
| MentalArith | Generic Adapter | 0.6229 ± 0.0271 | 0.5948, 0.6250, 0.6490 | 0.6597 ± 0.0371 |

Gain of DEFT over the Generic Adapter: **-0.028** on BCIC-IV-2a (paper +0.077) and **+0.027**
on MentalArith (paper +0.070). Neither meets the claim's criterion (gain >= 0.03 and larger than
the seed sd). All four of our means are below the paper's.

## Why this is not yet a verdict

1. **Our baseline is low too.** The Generic Adapter is 0.05 (BCIC-IV-2a) and 0.04 (MentalArith)
   below the paper's own number for it, so the released launcher may not be the paper's exact
   configuration. `TRAINING.md` gives a range for one loss weight on CBraMod ("0.01-0.02"),
   which suggests per-dataset settings that `train_main.sh` does not carry.
2. **The claim is condensed.** The numbers come from the hackathon dataset, not yet checked
   against the paper's table.
3. **Three seeds, tiny test sets.** BCIC-IV-2a is tested on 2 people; seed sd is up to 0.04.

## Things found on the way (to verify)

- **MentalArith "subject" ids are recordings, and each recording has one label.** The upstream
  preprocessing stores `subject = "Subject00_1"` (rest) or `"Subject00_2"` (task), and the label
  is that suffix. Training sees 52 "subjects" for 26 people (`subject_confusion_num_subjects: 52`).
  DEFT's style losses are keyed on this id, so on this dataset the style id determines the class.
  Whether the paper's runs used the same ids is not known.
- **`style_cl` is exactly 0.0 in validation and test on BCIC-IV-2a** (non-zero on MentalArith).
  Training totals show the auxiliary losses are active; whether the contrastive term is active
  in training on BCIC-IV-2a needs checking.

## Next

Check the paper's table and per-dataset hyperparameters; run vanilla fine-tuning
(`finetune_standard.py`); random-init backbone control; MentalArith re-run with person-level
subject ids; 5 more seeds on the arm pair.

Compute so far: 12 runs of 1-2 minutes plus smoke tests and data preparation, under 1 GPU-hour.
