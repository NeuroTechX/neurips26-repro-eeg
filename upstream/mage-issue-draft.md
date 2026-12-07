DRAFT, not posted. For github.com/kietdoan/MAGE (new issue). Morgan posts it.

Title: Reproducing the PhysioNet-MI frozen-encoder result: launcher, subjects and table row

Thanks for releasing the code and checkpoint. I am reproducing the PhysioNet-MI result with the
frozen encoder, using this repository at 1dbbd53 and `ckpts/mage.ckpt`.

With the encoder frozen and `run_physiomi_kfold` as coded, I get, over three seeds:

| test, % | balanced accuracy | Cohen's kappa |
|---|---|---|
| released checkpoint | 60.21 ± 2.29 | 46.96 |
| randomly initialised encoder, same protocol | 56.02 ± 1.85 | 41.40 |

Per seed the released checkpoint gives 61.19, 61.84 and 57.59.

Could you help me match the paper's setup?

1. The repository has launchers for FACED and Sleep-EDFx only. I adapted
   `train_faced_multi_scale.sh`, changing the task, the data path, `--in_chans 64` and
   `--seq_len 800`. Which hyperparameters did you use for PhysioNet-MI?
2. `prepare_physiomi.py` takes `files[:70]` and `files[90:109]`, so subjects S071 to S090 are not
   in the database (89 of 109 subjects). Is that intended, and is it what the paper used?
3. The folds are built from the run seed, so different seeds test on different subjects, and the
   code rotates 4 validation folds. Is the paper's ± a spread over validation folds with one
   fixed test set, or over seeds? Which seed fixes the test fold?
4. Table 1 of arXiv v2 lists MAGE at 62.69 ± 3.59 and "MAGE-froz" at 64.08 ± 3.51. Which row is
   the frozen-encoder result, and is there an earlier version with 62.31 ± 0.63?
5. Did you run a random-initialisation control for the frozen encoder? In my runs it reaches
   56.0%, which is within the range of the pretrained baselines in Table 1.

6. How was the CSBrain baseline run on PhysioNet-MI: frozen or fine-tuned, with which head? On
   the same folds I get about 50% with CSBrain frozen (its own MLP head) and 59.6% with CSBrain
   fully fine-tuned, which is close to the figure in your table.

Full logs, per-run metrics and the exact commands are in <repository URL once public>.
