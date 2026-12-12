# LM3–IAN selective review

This repository contains selected computational methods associated with the accompanying research article. It is not a complete reproduction package.

**Article.** Kuiyao Qiao, Weitao Gong, Dongyu Bao, Yue Shen and Haiyan Qin. “Automated mandibular third molar–canal assessment with clinically anchored selective review: a retrospective cone-beam computed tomography study.” *BMC Oral Health*. Accepted for publication. See `CITATION.cff` for the article citation.

| Method | File and entry point |
| --- | --- |
| Segmentation configuration | `segmentation/training_instructions.md` documents the recorded training and inference settings. `configs/model_configuration.json` contains the model label map and saved architecture, preprocessing and inference configuration from Additional file 2. |
| Orientation | `segmentation/inference/input_frame_adapter.py` contains the signed-axis transform and the paired input and output array operations from the corrected inference workflow. |
| Anatomical eligibility and distance | `analysis/ROI_LOCATOR_CODE.py` provides `localize(prediction, affine, target_side, semantic_map, roi_policy)`. It checks jaw support, posterior anchors and target uniqueness, then measures the closest natural tooth and canal surface voxel centres in physical space. Its return includes availability, review flags and reasons for abstention. |
| Anatomical settings | Use `configs/roi_policy.json` for the code’s argument names and `model_configuration.json` → `labels` for the semantic map. `configs/anatomical_constants.json` preserves the article’s parameter names and descriptions. |
| Statistical rules | `analysis/clinical_canonical_rules.py` contains the classification and agreement functions supplied with Additional file 2. |
| Calibration and review | `analysis/calibration_and_review_functions.py` contains selected Additional file 2 functions. `fit` estimates cohort-specific offsets, contact thresholds and review cutoffs. `apply` selects the opposite cohort’s parameters. `route`, `exam_route` and `routing_metrics` implement tooth-level routing, examination-level routing and descriptive counts or rates. |

The geometry entry point expects a model-label array in IJK order, its corresponding voxel-centre IJK-to-RAS affine in millimetres, and target FDI 38 or 48. The locator computes six-neighbour surfaces on native components before restricting canal points to the ROI. The ROI expansion is 20 mm. A nearest point within the 2 mm boundary buffer or a selected tooth touching the acquisition boundary limits measurement. Check the returned review and availability fields before using a distance.

### Run the CPU examples

With Python, NumPy, SciPy and pandas available, run these commands from the repository root.

```text
python examples/synthetic_demo.py
python examples/synthetic_review.py
```

The geometry example supplies a target component and ROI directly, then checks the 2.1 mm distance between two synthetic blocks. It does not exercise full jaw and anchor localization. The review example fits on one synthetic source cohort and applies its parameters to a separate target cohort. Neither example measures clinical performance.

### Data and scope

The segmentation network was trained exclusively on the 480 public ToothFairy2 volumes. The hospital cohorts were used for anatomical measurement rule development, clinical reference construction, parameter fitting and workflow evaluation.

Hospital images, clinician records, case-level clinical data, associated derived files and trained model weights are not included.

The training and inference launchers, individual frame bindings, clinical input preparation, case-specific rules, fitted clinical parameters and full statistical orchestration are outside this collection. Additional statistical and validation materials accompany the article in Additional file 2. The orientation extract and training instructions have not been tested as an end-to-end segmentation pipeline.

Obtain public data from the official projects under their access and use conditions. ToothFairy3 Set C was the article’s public external evaluation source. [ToothFairy2 dataset](https://toothfairy2.grand-challenge.org/dataset/) · [ToothFairy3 project](https://ditto.ing.unimore.it/toothfairy3/)

Research use only. Not intended for clinical decision-making.

## License

This repository is made available for non-commercial academic research, education and personal study under the Non-Commercial Research Use License.

Commercial use, including commercial research and development, product integration and commercial distribution, requires prior written permission from the relevant copyright holders.

The software is provided for research purposes only and is not intended for clinical decision-making.

See [LICENSE](LICENSE) for the full terms. Third-party components remain subject to their respective licences.
