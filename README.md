# Reproductions of NeurIPS 2026 EEG foundation-model claims

Independent reproductions of two claims from NeurIPS 2026 EEG foundation-model papers, run on
Modal from the authors' released code and checkpoints. They are worked examples for the
NeuroTechX review *Deep Learning for EEG Analysis, 2019–2026*
([site](https://neurotechx.github.io/ComputationalReviewDLEEG/),
[repository](https://github.com/NeuroTechX/ComputationalReviewDLEEG)), which finds that
random-initialisation controls and split protocols are reported unevenly for these models.

The claims are taken from the dataset of the NeurIPS 2026 ML Intern Repro Hackathon
(`Neurips-2026-MLIntern-Repro/papers`), where each is condensed by the dataset's authors and comes
with a falsification criterion. These reproductions were not entered in the hackathon.

## Results

| paper | claim | runs | proposed verdict | report |
|---|---|---|---|---|
| DEFT (arXiv 2610.14497) | With CBraMod, DEFT beats a parameter-matched Generic Adapter by about 0.07 balanced accuracy on BCIC-IV-2a and MentalArith | 221 | Not reproduced with the released code: below the Generic Adapter on BCIC-IV-2a (−0.03 on the paper's split, and in 9 of 9 rotations of the test subjects), above it by less than claimed on MentalArith (+0.04) | [REPORT_deft.md](REPORT_deft.md) |
| MAGE (arXiv 2611.09928) | Frozen MAGE reaches 62.3% balanced accuracy on PhysioNet-MI, about 2 points above CSBrain | 6 + 12 for CSBrain | Partly reproduced: 60.2 ± 2.3% over three seeds. Against CSBrain on the same folds, MAGE leads by 10 points if CSBrain is frozen and by 0.6 if it is fine-tuned; the paper's CSBrain figure matches the fine-tuned one | [REPORT_mage.md](REPORT_mage.md) |

Things the reports find beyond the verdicts:

- **DEFT.** Vanilla fine-tuning reproduces the paper, so data, checkpoint and evaluation match;
  the gap is specific to the adapter runs. The released launcher leaves the paper's
  subject-balanced sampler off. The BCIC-IV-2a test set is two people, and the same seed run twice
  differs by up to 0.08, so three seeds cannot resolve a 0.03 gap on that split. Rotating the test
  pair over all nine subjects (81 runs) resolves it: DEFT is 0.028 below the Generic Adapter.
- **MAGE.** A randomly initialised, frozen encoder reaches 56.0% under the same protocol, so
  pretraining adds about 4 points. The released preprocessing uses 89 of the 109 subjects, and the
  run seed changes which subjects are tested. The MAGE repository has no baseline code; our
  frozen CSBrain reaches about 50% and our fully fine-tuned CSBrain 59.6%, level with frozen MAGE.

**The authors have not yet been contacted.** The questions for them are drafted in
[`upstream/`](upstream/). Both training commands for the comparison arms had to be reconstructed
in part, as each report states; treat the verdicts as statements about what the public code and
checkpoints produce, not about the papers' unreleased configurations.

## Layout

| path | contents |
|---|---|
| `claims/*.yaml` | The claim, its numbers, metric and falsification criterion, and the pinned upstream commit |
| `modal_apps/` | Modal apps: data preparation, smoke runs and the training arms |
| `results/` | Per-run `metrics.json`, logs and upstream summaries (239 runs) |
| `analysis/` | Scripts that rebuild every table in the reports from `results/` |
| `upstream/` | Draft issues for the two upstream repositories (not posted) |

## Re-running

    pip install modal && modal setup
    modal run -m modal_apps.deft::prep      # data + checkpoint onto the Volume, split report
    modal run -m modal_apps.deft::smoke     # 1 epoch per arm
    modal run -m modal_apps.deft::core      # Generic Adapter vs DEFT, seeds 0-2
    modal run -m modal_apps.deft::rotation  # BCIC-IV-2a, test subjects rotated over all nine
    python analysis/verdict.py              # DEFT tables and criterion from results/
    python analysis/rotation.py             # rotation tables
    python analysis/mage_table.py           # MAGE table from results/
    modal run -m modal_apps.csbrain::prep   # then ::feats, ::core and ::anchor
    python analysis/csbrain_table.py        # CSBrain on MAGE's folds

Compute used: about 5.4 GPU-hours for the 221 DEFT runs, 3.0 for the 6 MAGE runs and 8.6 for the
CSBrain arm, on NVIDIA
A10/A10G instances (summed from the recorded wall times; data preparation not included).

## Licence and upstream code

The code and reports here are MIT-licensed. None of the upstream repositories
([DEFT](https://github.com/wythedee/DEFT), [MAGE](https://github.com/kietdoan/MAGE),
[CSBrain](https://github.com/yuchen2199/CSBrain)) states a
licence, so none of their code or weights is included: the Modal images clone them at the pinned
commits at build time. The CBraMod checkpoint (`weighting666/CBraMod`) is Apache-2.0 and is
downloaded at run time.
