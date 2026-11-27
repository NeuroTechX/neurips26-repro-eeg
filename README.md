# NeurIPS 2026 EEG reproductions (ML Intern Repro Hackathon)

Reproductions of NeurIPS 2026 EEG foundation-model claims, run on Modal, as examples for the
NeuroTechX review "Deep Learning for EEG Analysis, 2019-2026"
(github.com/NeuroTechX/ComputationalReviewDLEEG).

| paper | claim file | status | report |
|---|---|---|---|
| DEFT (arXiv 2610.14497) | `claims/deft.yaml` | 140 runs; proposed verdict: not reproduced with the released code | `REPORT_deft.md` |
| MAGE (arXiv 2611.09928) | `claims/mage.yaml` | 6 runs; proposed verdict: partly reproduced, CSBrain comparison untested | `REPORT_mage.md` |

Upstream code is cloned at pinned commits inside the Modal images and is not included here
(neither repository states a licence). Run logs and metrics are in `results/`.

    modal run -m modal_apps.deft::prep      # data + checkpoint onto the Volume, split report
    modal run -m modal_apps.deft::smoke     # 1 epoch per arm
    modal run -m modal_apps.deft::core      # Generic Adapter vs DEFT, seeds 0-2
    python analysis/verdict.py              # table and criterion from results/
