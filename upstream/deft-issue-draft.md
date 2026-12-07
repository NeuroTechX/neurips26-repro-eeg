DRAFT, not posted. For github.com/wythedee/DEFT (new issue). Morgan posts it.

Title: Reproducing Table 1 (CBraMod, BCIC-IV-2a / MentalArith): which configuration?

Thanks for releasing the code. I am reproducing the CBraMod rows of the main table for
BCIC-IV-2a and MentalArith, using this
repository at 875b95f and the public CBraMod checkpoint (hf.co/weighting666/CBraMod).

The data preparation matches your table exactly (BCIC-IV-2a 2784/1152/1152, MentalArith
1247/240/220, same subject splits), and vanilla fine-tuning reproduces the paper:

| test B-ACC, 8 seeds | vanilla | Generic Adapter (MODE=baseline) | DEFT (MODE=deft) |
|---|---|---|---|
| BCIC-IV-2a, ours | 0.473 ± 0.042 | 0.430 ± 0.030 | 0.397 ± 0.013 |
| BCIC-IV-2a, paper | 0.463 ± 0.033 | 0.481 ± 0.040 | 0.558 ± 0.031 |
| MentalArith, ours | 0.610 ± 0.025 | 0.632 ± 0.034 | 0.675 ± 0.036 |
| MentalArith, paper | 0.632 ± 0.015 | 0.660 ± 0.037 | 0.729 ± 0.006 |

The adapter runs use `CBraMod/scripts/train_main.sh` unchanged (20 epochs, lr 1e-4,
`--select_best_by val`), seeds 0-7. On BCIC-IV-2a DEFT comes out below both baselines.

Could you help me find what differs from the runs behind the table?

1. `train_main.sh` does not pass `--subject_samples`, so the subject-balanced sampler described
   in the paper is off (default 0). Which value did you use? I tried 2, 4 and 8; none brings
   DEFT above the Generic Adapter on BCIC-IV-2a.
2. `TRAINING.md` lists lambda_sty as "0.01-0.02" for CBraMod. Are the loss weights per dataset,
   and what are they for these two datasets?
3. Is the Generic Adapter in the paper exactly `MODE=baseline` (all auxiliary losses 0,
   `--bypass_mid_mlp --bypass_content_proj`)?
4. In `preprocessing_stress.py` the `subject` field is the file stem (`Subject00_1`,
   `Subject00_2`), so the two recordings of one person are different subjects (52 ids for 26
   people) and each id has a single label. Is that intended for the style losses?
5. Appendix F.2 says the Generic Adapter is parameter-matched and uses the subject-balanced
   sampler. Does `MODE=baseline` have the same parameter count as `MODE=deft`?
6. Same-seed reruns on BCIC-IV-2a differ by up to 0.08 B-ACC on our hardware (A10G, torch 2.5.1).
   Which torch / CUDA versions did you use, and were your runs deterministic?

Full logs, per-run metrics and the exact commands are in <repository URL once public>.
