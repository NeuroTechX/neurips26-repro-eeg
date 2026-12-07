# DEFT (arXiv 2610.14497): reproduction report

Date: 2026-11-27. 140 runs on Modal (A10G), about 4.5 GPU-hours.

## Proposed verdict

**Not reproduced with the released code.** The claim has two parts and its own criterion fails
if either does:

- **BCIC-IV-2a: falsified.** DEFT is *below* the Generic Adapter in every configuration we ran
  (gain -0.02 to -0.06; 1 win in 8 seeds as released). The paper reports +0.077.
  Rotating the test pair over all nine subjects gives the same answer: −0.028, below the
  Generic Adapter in 9 of 9 rotations.
- **MentalArith: supported in direction, smaller in size.** DEFT gains +0.043 over the Generic
  Adapter (8 seeds, 7 wins) as released; the paper reports +0.070.

- **Against vanilla fine-tuning** (the claim's second comparison): DEFT is 0.076 *below* vanilla
  on BCIC-IV-2a (paper +0.095) and 0.064 above it on MentalArith (paper +0.098).

**The vanilla baseline reproduces the paper** (0.473 vs 0.463 on BCIC-IV-2a; 0.610 vs 0.632 on
MentalArith), so data, checkpoint and evaluation match the paper's. The gap is specific to the
adapter runs: our DEFT is 0.397 vs the paper's 0.558 on BCIC-IV-2a and 0.675 vs 0.729 on
MentalArith. Either the released adapter launcher is not the configuration behind the paper's
table, or the table's DEFT numbers do not come from this code. The verdict is about what the
public code and checkpoint produce.

## What was run

- `github.com/wythedee/DEFT` at `875b95f`, unmodified, torch 2.5.1. `CBraMod/scripts/train_main.sh`,
  `MODE=baseline` (Generic Adapter) and `MODE=deft`, 20 epochs, best epoch chosen on validation,
  test balanced accuracy reported at that epoch. Each run's launcher edits are in its `metrics.json`.
- Backbone: public CBraMod checkpoint (`hf.co/weighting666/CBraMod`, Apache-2.0).
- Data from the upstream preprocessing scripts. Splits match the paper's table exactly:
  BCIC-IV-2a 2784/1152/1152 samples, 5/2/2 subjects (test A08-A09); MentalArith 1247/240/220,
  26/5/5 people. No person is in two splits.
- Numbers checked against the paper (arXiv HTML, v1): DEFT and vanilla values confirmed in
  Table 1; the Generic Adapter values are from Table 15 (Appendix F.2).

## Results

Test balanced accuracy, mean ± sd over seeds. "wins" = seeds where DEFT beats the Generic Adapter.
Criterion (from the claim): gain >= 0.03 and larger than either arm's seed sd.

| dataset | configuration | seeds | Generic Adapter | DEFT | gain | wins | criterion |
|---|---|---|---|---|---|---|---|
| BCIC-IV-2a | as released (sampler off) | 8 | 0.4299 ± 0.0298 | 0.3968 ± 0.0132 | -0.0331 | 1/8 | not met |
| BCIC-IV-2a | repeat of as released | 3 | 0.4563 ± 0.0596 | 0.3990 ± 0.0049 | -0.0573 | 0/3 | not met |
| BCIC-IV-2a | sampler K=2 | 3 | 0.4164 ± 0.0311 | 0.3981 ± 0.0245 | -0.0182 | 2/3 | not met |
| BCIC-IV-2a | sampler K=4 | 3 | 0.4225 ± 0.0273 | 0.3892 ± 0.0091 | -0.0333 | 0/3 | not met |
| BCIC-IV-2a | sampler K=8 | 8 | 0.4490 ± 0.0380 | 0.3958 ± 0.0072 | -0.0532 | 1/8 | not met |
| BCIC-IV-2a | random-init backbone | 3 | 0.3990 ± 0.0246 | 0.3819 ± 0.0063 | -0.0171 | 1/3 | not met |
| BCIC-IV-2a | *paper* | 3 | 0.4806 | 0.5579 | +0.0773 | | |
| MentalArithmetic | as released (sampler off) | 8 | 0.6316 ± 0.0338 | 0.6745 ± 0.0363 | +0.0428 | 7/8 | met |
| MentalArithmetic | repeat of as released | 3 | 0.6142 ± 0.0301 | 0.6497 ± 0.0085 | +0.0354 | 2/3 | met |
| MentalArithmetic | sampler K=2 | 3 | 0.6375 ± 0.0227 | 0.6476 ± 0.0341 | +0.0101 | 2/3 | not met |
| MentalArithmetic | sampler K=4 | 3 | 0.6521 ± 0.0611 | 0.6858 ± 0.0658 | +0.0337 | 2/3 | not met |
| MentalArithmetic | sampler K=8 | 8 | 0.6194 ± 0.0367 | 0.6543 ± 0.0410 | +0.0349 | 5/8 | not met |
| MentalArithmetic | person-level ids | 3 | 0.6229 ± 0.0271 | 0.6608 ± 0.0241 | +0.0378 | 3/3 | met |
| MentalArithmetic | person-level ids, sampler K=8 | 3 | 0.6358 ± 0.0592 | 0.6337 ± 0.0576 | -0.0021 | 2/3 | not met |
| MentalArithmetic | random-init backbone | 3 | 0.5785 ± 0.0153 | 0.5771 ± 0.0467 | -0.0014 | 2/3 | not met |
| MentalArithmetic | *paper* | 3 | 0.6597 | 0.7292 | +0.0695 | | |

| dataset | vanilla (ours, 8 seeds) | vanilla (paper) | Generic Adapter (ours) | DEFT (ours) | DEFT - vanilla (ours) | DEFT - vanilla (paper) |
|---|---|---|---|---|---|---|
| BCIC-IV-2a | 0.4730 ± 0.0421 | 0.4630 | 0.4299 ± 0.0298 | 0.3968 ± 0.0132 | -0.0762 | +0.0949 |
| MentalArithmetic | 0.6102 ± 0.0253 | 0.6316 | 0.6316 ± 0.0338 | 0.6745 ± 0.0363 | +0.0643 | +0.0976 |

Same seed, same configuration, run twice (|difference| in test B-ACC):
  BCIC-IV-2a generic_adapter: 0.0087, 0.0139, 0.0816
  BCIC-IV-2a deft: 0.0234, 0.0000, 0.0113
  MentalArithmetic generic_adapter: 0.0000, 0.0260, 0.0000
  MentalArithmetic deft: 0.0000, 0.0000, 0.0000

## Subject rotation on BCIC-IV-2a

The paper's split tests on two people, which finding 5 shows is too few to resolve the claimed
gap. To get a comparison that can, the split was rotated over all nine subjects: rotation *r*
tests on subjects *r* and *r*+1, validates on the next two and trains on the other five, so the
5/2/2 structure is kept and every subject is tested twice. Samples are the upstream ones,
regrouped; launchers and hyperparameters are unchanged. 9 rotations x 3 arms x 3 seeds = 81 runs
(`modal run -m modal_apps.deft::rotation`, tables from `analysis/rotation.py`).

Test balanced accuracy, mean over 3 seeds:

| rotation | test subjects | seeds | vanilla | Generic Adapter | DEFT | DEFT - GA | DEFT - vanilla |
|---|---|---|---|---|---|---|---|
| 0 | A01+A02 | 3 | 0.5014 | 0.5012 | 0.4488 | -0.0524 | -0.0527 |
| 1 | A02+A03 | 3 | 0.6183 | 0.5932 | 0.5425 | -0.0506 | -0.0758 |
| 2 | A03+A04 | 3 | 0.5764 | 0.5515 | 0.5414 | -0.0101 | -0.0350 |
| 3 | A04+A05 | 3 | 0.4526 | 0.4391 | 0.4205 | -0.0186 | -0.0322 |
| 4 | A05+A06 | 3 | 0.4676 | 0.4676 | 0.4549 | -0.0127 | -0.0127 |
| 5 | A06+A07 | 3 | 0.5613 | 0.5556 | 0.5379 | -0.0177 | -0.0234 |
| 6 | A07+A08 | 3 | 0.5801 | 0.5495 | 0.5122 | -0.0373 | -0.0680 |
| 7 | A08+A09 | 3 | 0.5211 | 0.4971 | 0.4468 | -0.0503 | -0.0744 |
| 8 | A09+A01 | 3 | 0.5211 | 0.5139 | 0.5093 | -0.0046 | -0.0119 |

Over the 27 (rotation, seed) pairs: vanilla 0.533, Generic Adapter 0.519, DEFT 0.491.

- **DEFT − Generic Adapter: −0.028** (95% interval −0.040 to −0.016, bootstrap over rotations).
  DEFT is ahead in 4 of 27 runs and in 0 of 9 rotations. The paper reports +0.077.
- **DEFT − vanilla: −0.043** (95% interval −0.058 to −0.027). DEFT is ahead in 2 of 27 runs and
  in 0 of 9 rotations. The paper reports +0.095.

So the BCIC-IV-2a result does not depend on the two test subjects of the paper's split: with the
released code, DEFT is below both baselines whichever pair is held out. Limits: adjacent rotations
share a test subject, so the nine are not independent and the interval is somewhat too narrow;
rotation 7 has the paper's test pair but different validation and training subjects, so it is
not the paper's split; the vanilla command is reconstructed, as above.

## Findings

1. **The released launcher leaves the subject-balanced sampler off.** The paper says a
   subject-balanced sampler gives every anchor a same-subject positive; `train_main.sh` never
   passes `--subject_samples` (default 0). Turning it on (2, 4 or 8 samples per subject) does
   not help DEFT on BCIC-IV-2a and does not clearly help on MentalArith.
2. **On MentalArith the "subject" id is a recording, and each recording has one class.**
   Upstream stores `Subject00_1` (rest) and `Subject00_2` (task) as different subjects: 52 ids
   for 26 people, each id tied to one label. Rebuilding the data with one id per person keeps
   the gain with the sampler off (+0.038, 3/3 seeds) and loses it with the sampler on (-0.002),
   so the confound is not what produces the released-configuration gain. Three seeds each.
3. **DEFT's gain needs the pretrained backbone.** With a randomly initialised CBraMod the gain
   is -0.017 (BCIC-IV-2a) and -0.001 (MentalArith).
4. **Pretraining itself adds little on BCIC-IV-2a here.** Generic Adapter: 0.430 pretrained vs
   0.399 random-init (3 seeds). On MentalArith: 0.632 vs 0.579.
5. **BCIC-IV-2a is not repeatable at the seed level.** The same seed and configuration run twice
   differs by up to 0.08 in balanced accuracy; MentalArith repeats exactly in 10 of 12 pairs.
   The test set is two people. A 3-seed comparison on this split cannot resolve a 0.03 gap.
6. **`style_cl` reads exactly 0.0 in validation and test on BCIC-IV-2a because of how the
   evaluation batches fall, not because the loss is off.** The evaluation loaders are not
   shuffled, and each validation and test subject has 576 windows, exactly 9 batches of 64. If
   the windows are stored subject by subject, as the exact zero in every run indicates, each
   evaluation batch holds one subject. The
   InfoNCE term then has positives and no negatives and evaluates to 0. On MentalArith the
   per-recording ids do not align with batches, so the value is non-zero. Training batches are
   shuffled across the 5 training subjects, and the logged training total exceeds the task loss
   (1.686 against 1.385 at epoch 1, seed 0), so the auxiliary losses are active in training.
   The per-term training value of `style_cl` is not logged; this is inferred from the code
   (`InfoNCELoss` in `disentangle_v7/model.py`) and the split sizes. It does not explain why
   DEFT underperforms on this dataset.
7. **The paper's Generic Adapter uses the subject-balanced sampler; the released baseline
   launcher does not.** Appendix F.2 defines the Generic Adapter as a parameter-matched MLP
   between backbone and classifier that keeps the task loss and shares DEFT's split, sampler
   and backbone update policy. `MODE=baseline` in `train_main.sh` runs with the sampler off and
   passes `--bypass_mid_mlp --bypass_content_proj`; whether that is the parameter-matched
   control of the paper is one of the questions in the issue draft. The paper's Generic Adapter
   and DEFT values in our tables are from its Table 15, now read directly.

## Corrections to our own runs

The first "random-init" batch was not random-init: removing `--use_pretrained_weights` has no
effect because upstream defaults it to on. Those 12 runs are kept as `repeat-*` (exact repeats)
and the control was rerun with `--no-use_pretrained_weights`; `train` now asserts from the log
which branch ran.

## Not done

- Vanilla was run with a reconstructed command (upstream ships no launcher for it):
  `finetune_v7.py --data_backend standard` with the shared hyperparameters of `train_main.sh`.
- Counting parameters in the `MODE=baseline` and `MODE=deft` models, to test whether the released
  baseline is parameter-matched as the paper's Generic Adapter is.
- Asking the authors for the configuration behind Table 1. This is the obvious next step before
  a "falsified" label is published; neither repository states a licence, so nothing of theirs is
  redistributed here.
