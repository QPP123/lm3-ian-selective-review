# Final segmentation model

The study used a single residual-encoder 3D U-Net within nnU-Net v2. The execution wrapper was `S3Trainer`, which inherits `nnUNetTrainer_onlyMirror01`. The checkpoint identifies the latter as its trainer. Additional file 1, Table S3 gives the model specification. Additional file 2 supplies the machine-readable configuration and label map in this collection.

| Setting | Recorded value |
| --- | --- |
| Dataset and fold | `Dataset112_ToothFairy2`, fold `all`, 480 public volumes, one CBCT input channel, background and 42 foreground classes |
| Planner, plans and configuration | `nnUNetPlannerResEncL`, `nnUNetResEncUNetLPlans_S0_22G`, `3d_fullres` |
| Initialisation and endpoint | Random He initialisation, seed 20260916. Training ended at epoch 1,000 with 250 training iterations per epoch. The selected weights came from the predeclared final checkpoint. |
| Preprocessing | Default preprocessor, 0.3 mm isotropic spacing, per-image z-score, no foreground normalisation mask |
| Architecture | Six encoder stages with 32, 64, 128, 256, 320 and 320 features. The configuration file gives strides, residual blocks, decoder and resampling settings. |
| Training | Patch 112 × 224 × 224 (z, y, x), batch 2. SGD with Nesterov momentum 0.99, initial learning rate 0.01, weight decay 0.00003 and polynomial decay exponent 0.9. FP16 autocast and gradient scaling. |
| Loss and monitoring | Foreground soft Dice and cross-entropy with deep supervision. Fifty in-sample patch-validation iterations per epoch. |
| Training software | Python 3.11.9, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 91900, nnU-Net v2 2.8.1, dynamic-network-architectures 0.4.4, NumPy 2.4.6 and blosc2 4.12.0. |

### Historical invocation

The initial trainer process used `python -u -B s3_train.py`. The retained continuation used `python -u -B trainer_v305.py`. These commands show the worker entry points with machine paths removed. The custom wrapper relies on original membership manifests, data-loader recovery and checkpoint supervision. Those dependencies and scripts are outside this candidate.

### Inference and orientation

The recorded inference used SimpleITKIO, a sliding-window step of 0.5, Gaussian fusion, mirroring on array axes 0 and 1, and native CPU FP16 accumulation during GPU inference. Plans transpose forward and backward were both the identity permutation. Model labels 34 and 42 represent FDI 38 and 48, labels 3 and 4 denote left and right inferior alveolar canals, and label 1 is the mandible. Use the contiguous model IDs in the supplied map.

The training frame’s positive z, y and x directions were inferior, posterior and right. The corrected pipeline used source-bound orientation metadata to derive flips, applied them to the input array, and inverted them on output to return the segmentation to the native grid. Semantic labels were preserved. The retained functions are `derive_transform`, `forward_raw`, `inverse_segmentation` and `FrameApplication`. The forward operation expects channel–z–y–x input and the inverse expects a z–y–x segmentation. The geometry module separately expects an IJK array with the matching RAS affine.

The full nnU-Net prediction and study-specific frame-binding loader are outside the package. Geometry and routing examples run independently of nnU-Net. The historical local inference and statistical stages have no separate archived package-version log.

