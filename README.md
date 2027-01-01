# Facial Expression & Gender Recognition: Active Appearance Models vs. Keras CNNs

Project implementation for **USTH BC4.04b — Machine Learning & Deep Learning Applications** (Cohn-Kanade dataset), strictly following the course specification in `instruction_slides/` (Slides 60–65) using a **Conda** Python environment.

This repository preserves all original lecture data, papers, and source code untouched in `data_folder/`, provides bug-fixed standalone scripts and unit tests in `src/` and `tests/`, and implements reproducible end-to-end training and benchmarking pipelines for:

1. **Active Appearance Models (AAM) + Orange Data Mining / scikit-learn baselines** (Emotion, Subject, and Gender classification).
2. **Keras 3 CNNs, Transfer Learning, and Multimodal Hybrid models** for 7-class **Facial Expression Recognition** (with texture resizing, class imbalance mitigation, and literature-inspired architectures).
3. **Gender Recognition** on the 123 Cohn-Kanade subjects (comparing AAM+SVM against custom CNNs and ImageNet transfer learning under strict subject-disjoint evaluation).

---

## 1. Course Requirements & Work Plan Mapping (`instruction_slides/`)

| Course Phase (Slides 60–65) | Required Actions | Project Implementation |
| --- | --- | --- |
| **Days 1–2**: Setup, AAM Theory & Source Code Audit | Configure Python environment; read Cootes et al. (1998) & Edwards et al. (1998); inspect & fix bugs in lecturer code; describe all standalone scripts (`__name__ == '__main__'`); test Orange workflows (`cohn-kanade-organised-aam-emotion.ows`). | Conda env `usth-bc404b` (`environment.yml`); bug-fixed scripts in `src/`; unit tests in `tests/test_fixed_code.py`; automated Orange3 + scikit-learn runner `src/run_aam_baselines.py`. |
| **Days 2–4**: Keras CNN Facial Expression Recognition | Inspect `cnn_emotion.py`; define an incremental workflow before full training; explore texture resizing, class imbalance, transfer learning, and literature-inspired CNN architectures; benchmark using identical evaluation metrics. | Bug-fixed standalone `src/cnn_emotion.py`; architectures in `src/cnn_architectures.py`; 4-suite benchmark in `src/run_cnn_emotion.py` (`results/cnn_emotion_results.json`). |
| **Days 4–5**: Gender Recognition | Annotate subjects for gender and implement a gender recognition classifier benchmarked against the AAM+SVM baseline. | Official 123-subject labels in `src/cohn_kanade_gender_update.py`; AAM+SVM gender baselines in `src/run_aam_baselines.py`; 3-suite CNN/Transfer Learning benchmark in `src/run_cnn_gender.py` (`results/cnn_gender_results.json`). |
| **Benchmarking & Reporting** | Cite Cootes (1998) and research articles; describe method advantages; compare with identical evaluation metrics. | Shared metric suite in `src/dataset_utils.py` (`Accuracy`, `Balanced Accuracy`, `Macro F1`, `ROC-AUC`, confusion matrices); presentation skipped (plain LaTeX report deliverable). |

---

## 2. Repository Structure

```text
.
├── environment.yml                         # Exported Conda environment (usth-bc404b, Linux CUDA)
├── instruction_slides/                     # Project requirement slides (Slides 60–65)
├── data_folder/                            # Original lecture files (kept unmodified)
│   ├── cohn-kanade-organised/              # 920 PNG images, 68-pt *_landmarks.txt, *_emotion.txt
│   ├── for_usth_students_source_code/      # Original lecturer scripts, pyproject.toml, 3 Orange .ows files
│   ├── cootes_edwards_taylor_1998_active_appearance_models.pdf
│   └── edwards_cootes_taylor_1998_aam_face_recognition.pdf
├── src/
│   ├── procrustes.py                       # Bug-fixed Procrustes similarity alignment
│   ├── shape.py                            # Bug-fixed Shape loader & standalone viewer
│   ├── shape_list.py                       # Bug-fixed GPA ShapeList & standalone viewer
│   ├── aam_base.py                         # Bug-fixed AAM base warping/rendering class
│   ├── aam_pca.py                          # Bug-fixed PCA-based AAM (shape + texture sub-models)
│   ├── aam_pca_train.py                    # Standalone AAM training CLI
│   ├── aam_pca_test.py                     # Standalone AAM reconstruction/eigenmode CLI
│   ├── aam_model_viewer.py                 # Bug-fixed PyQt6 interactive AAM viewer
│   ├── aam_orange_data_builder.py          # Standalone Orange .tab exporter (with optional gender)
│   ├── cnn_emotion.py                      # Bug-fixed standalone Keras CNN starter
│   ├── cohn_kanade_gender_update.py        # Official gender labels for all 123 CK subjects (0: Male, 1: Female)
│   ├── subject_genders.csv                 # CSV mirror of official gender labels (synced with cohn_kanade_gender_update.py)
│   ├── dataset_utils.py                    # Deterministic CK image/crop loader & shared metrics
│   ├── cnn_architectures.py                # Scratch CNNs, Transfer Learning & Hybrid CNN+AAM models
│   ├── run_aam_baselines.py                # Full AAM training + Orange3 + scikit-learn baselines
│   ├── run_cnn_emotion.py                  # 4-suite Keras CNN facial expression benchmark
│   └── run_cnn_gender.py                   # 3-suite Keras CNN gender recognition benchmark
├── tests/
│   └── test_fixed_code.py                  # Pytest suite verifying bug fixes in src/
└── results/                                # Generated models (.pkl), .tab, .npz, and JSON metrics
```

---

## 3. Dataset Overview

The dataset in `data_folder/cohn-kanade-organised/` contains **920 images** across **123 unique subjects** (593 recording sessions), each paired with 68 facial landmarks (`*_landmarks.txt`) and an emotion code (`*_emotion.txt`):

- **Emotion Task (7 classes, `n = 902`)**:
  - `0: Neutral` (593, 65.74%), `7: Surprise` (83, 9.20%), `5: Happiness` (69, 7.65%), `3: Disgust` (59, 6.54%), `1: Anger` (45, 4.99%), `6: Sadness` (28, 3.10%), `4: Fear` (25, 2.77%).
  - Code `2` (*Contempt*, 18 samples) is mapped to `'???'` in the lecturer's code and excluded from the 7-class emotion task (matching the `Select Rows` filter in `cohn-kanade-organised-aam-emotion.ows`).
- **Gender Task (2 classes, `n = 920`, 123 subjects)**:
  - Official subject-level labels in `src/cohn_kanade_gender_update.py` (`0: Male`, `1: Female`): **84 Female (68.29%)** / **39 Male (31.71%)**.
  - Image-level counts: **619 Female (67.28%)** / **301 Male (32.72%)**.

> **Note:** If `data_folder/cohn-kanade-organised/` is not yet extracted, reconstruct it from the split archives in `data_folder/`:
> ```bash
> cat data_folder/for_usth_students_data_reduced.zip.* > /tmp/ck_combined.zip
> unzip /tmp/ck_combined.zip -d data_folder/
> ```

---

## 4. Environment Setup (Conda)

Requires [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda. All commands below assume you are in the repository root directory.

### Option A: Exact Reproduction on Linux x86_64 with NVIDIA GPU

`environment.yml` captures the verified environment (Python 3.12.16, TensorFlow 2.22.1 with CUDA 12.9 / cuDNN 9.29, Keras 3.16.0, NumPy 2.5.5, OpenCV 5.1.0, scikit-learn 1.9.1, scikit-image 0.26.0, PyQt6 6.12.2, Orange3 3.41.0):

```bash
conda env create -f environment.yml
conda activate usth-bc404b
```

### Option B: Portable Fresh Conda Setup (Any Linux GPU/CPU, Windows, or macOS)

If `environment.yml` has platform-specific binary conflicts on another machine, create the Conda environment cleanly and install dependencies with `pip`:

```bash
conda create -n usth-bc404b python=3.12 -y
conda activate usth-bc404b

# 1) Install TensorFlow (choose ONE of the following lines):
pip install "tensorflow[and-cuda]~=2.18"   # Linux with NVIDIA GPU (recommended)
# pip install "tensorflow~=2.18"           # CPU-only or macOS / Windows native

# 2) Install remaining project dependencies (NOTE: pin numpy<2.6 for TensorFlow compatibility)
pip install "numpy>=2.1,<2.6" "keras~=3.8" "scipy~=1.14" "pandas~=3.0" \
    "matplotlib~=3.9" "opencv-python~=5.0" "scikit-image~=0.25" \
    "scikit-learn~=1.6" "joblib~=1.4" "PyQt6~=6.8" "orange3~=3.38" \
    "seaborn>=0.13" "pytest~=9.0"
```

> **Important NumPy Pin (`numpy<2.6`)**: NumPy 2.6.0 breaks TensorFlow 2.22 on import (`AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'`). Keep `numpy>=2.1,<2.6` (tested with `numpy==2.5.5`).

### Verify Installation & Bug-Fix Unit Tests

```bash
conda activate usth-bc404b

# Verify TensorFlow, Keras, Orange3, OpenCV, and GPU availability
python -c "
import tensorflow as tf, keras, cv2, sklearn, Orange
print('TF:', tf.__version__, '| Keras:', keras.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'))
"

# Run unit tests verifying all bug fixes in src/
pytest -v tests/test_fixed_code.py
```

Expected result: `5 passed` (verifying `procrustes.py`, `shape.py`, `shape_list.py`, `aam_pca.py`, and `cnn_emotion.py`).

---

## 5. Step-by-Step Training & Execution Guide

Execute the phases in order below. **Phase 1 (`run_aam_baselines.py`) must be completed before Phase 2 and Phase 3**, because `run_cnn_emotion.py` and `run_cnn_gender.py` load the cached AAM features and shape-normalized textures from `results/aam_warped_textures.npz`.

### Phase 1 (Days 1–2): Standalone AAM Scripts, Orange Workflows & Baseline Benchmark

#### 1.1 Run Standalone Lecturer Scripts (Bug-Fixed in `src/`)

All standalone scripts (`__name__ == '__main__'`) from the course package have been audited and fixed in `src/` (see file headers for exact bug-fix details):

```bash
# 1. Inspect a random Cohn-Kanade face image and its 68 landmarks
python src/shape.py data_folder/cohn-kanade-organised

# 2. Run Generalized Procrustes Analysis (GPA) on a subset (e.g., 50 shapes) and display alignment
python src/shape_list.py data_folder/cohn-kanade-organised -N 50

# 3. Train a quick prototype AAM on 50 shapes (fast check before full dataset training)
python src/aam_pca_train.py data_folder/cohn-kanade-organised -N 50 \
    --n_components_shape 0.98 --n_components_texture 0.98 \
    -O results/ck_aam_proto50.pkl

# 4. Train the full 98%-variance AAM on all 920 shapes (omit -N)
python src/aam_pca_train.py data_folder/cohn-kanade-organised \
    --n_components_shape 0.98 --n_components_texture 0.98 \
    -O results/ck_aam_98.pkl

# 5. Visualize mean shape/texture, top 5 eigenmodes, and reconstructions
#    (Add --save_dir results/aam_diag on headless servers without a display)
python src/aam_pca_test.py results/ck_aam_98.pkl \
    --input_dir data_folder/cohn-kanade-organised --n 6 --save_dir results/aam_diag

# 6. Launch interactive PyQt6 AAM slider viewer (requires a GUI display)
python src/aam_model_viewer.py results/ck_aam_98.pkl

# 7. Export AAM shape & texture PCA parameters to Orange .tab format
#    (includes D#gender from official src/cohn_kanade_gender_update.py by default)
python src/aam_orange_data_builder.py results/ck_aam_98.pkl \
    results/cohn-kanade-organised-aam.tab
```

#### 1.2 Run the Full AAM + Orange3 + scikit-learn Baseline Pipeline (Required)

This single script trains the full 98%-variance AAM (`32` shape PCA + `155` texture PCA = `187` features, mean texture mask `262×266` with `55,562` active pixels), exports the Orange `.tab` file, caches AAM features and warped textures (`64×64` and `96×96`), programmatically reproduces all lecturer Orange3 workflows, and evaluates scikit-learn baselines under both **5-fold Stratified** and **5-fold Subject-Disjoint** cross-validation:

```bash
python src/run_aam_baselines.py
```

**Generated Artifacts**:
- `results/ck_aam_98.pkl` — Serialized full AAM model (~68 MB, builds in ~1 min on CPU).
- `results/cohn-kanade-organised-aam.tab` — Orange Data Mining table (`s00..s31`, `t00..t154`, `D#subject`, `D#emotion`, `D#gender`).
- `results/aam_warped_textures.npz` — Cached shape/texture PCA vectors and shape-normalized warped face textures (`64×64`, `96×96`) required by Phase 2 & Phase 3.
- `results/aam_baselines.json` — Complete Orange3 and scikit-learn metrics for Emotion, Subject, and Gender.

#### 1.3 Optional: Interactive Orange Data Mining GUI Workflows

To visually inspect the lecturer's provided `.ows` workflows in Orange Data Mining:

```bash
orange-canvas data_folder/for_usth_students_source_code/cohn-kanade-organised-aam-emotion.ows
# Also available:
# orange-canvas data_folder/for_usth_students_source_code/cohn-kanade-organised-aam-emotion-balanced.ows
# orange-canvas data_folder/for_usth_students_source_code/cohn-kanade-organised-aam-subject.ows
```

In the Orange `File` widget, point the input file to `results/cohn-kanade-organised-aam.tab`.

---

### Phase 2 (Days 2–4): Facial Expression Recognition with Keras CNNs

#### 2.1 Incremental Prototyping Workflow (Fixed Starter `src/cnn_emotion.py`)

Following Slide 63 (*"define a convenient workflow, don't run learning on all examples from the dataset until everything is set to work"*), first validate the standalone fixed Keras CNN starter on a single train/test split:

```bash
# Subject-disjoint single-split verification (recommended; saves learning curves & confusion matrices)
python src/cnn_emotion.py data_folder/cohn-kanade-organised \
    -O results/cnn_starter_run \
    -M cnn_face_emotion \
    -E 40 \
    --img_size 64 \
    --subject_disjoint \
    --save_figs
```

Omit `--subject_disjoint` to reproduce the stratified 70/30 split protocol, or increase `--img_size 96` to test higher texture resolution.

#### 2.2 Full 4-Suite Facial Expression CNN & Transfer Learning Benchmark

Run the complete benchmark (`n = 902`, 7 classes, 123 subjects):

```bash
python src/run_cnn_emotion.py
```

`src/run_cnn_emotion.py` automatically runs 4 structured experimental suites and writes checkpoints incrementally to `results/cnn_emotion_results.json` after each model completes:

1. **Suite C — Architecture & Transfer Learning Benchmark (5-Fold Subject-Disjoint CV)** *(runs first; `Mini-Xception 96×96` and `VGG-FER CNN 96×96` results are reused in Suites A and B)*:
   - Scratch CNNs: `SimpleCNN (64×64)`, `VGG-FER CNN (96×96)`, `Mini-Xception (96×96)` (Arriaga et al., 2017).
   - Two-Stage ImageNet Transfer Learning (Stage 1 frozen head + Stage 2 top-layer fine-tuning with BatchNorm kept frozen): `MobileNetV2 (128×128)`, `VGG16 (128×128)`, `EfficientNetB0 (128×128)`.
   - Multimodal Hybrid Fusion: `Hybrid: VGG16 + AAM Shape`, `Hybrid: MobileNetV2 + AAM Shape`.
   - Zero-extra-cost Probability Ensembles & Late Fusion: `5-CNN Landmark-Free Ensemble`, `AAM-SVM + Best CNN`, `AAM-SVM + 5-CNN Ensemble`.
2. **Suite A — Input Representation, Texture Resizing & Preprocessing Ablation (`Mini-Xception`, 5-Fold Subject-Disjoint CV)**:
   - Compares `Tight Crop 64×64`, `Tight Crop 96×96`, `Tight Crop 128×128`, `Tight Crop + CLAHE 96×96`, `Face Margin Crop 96×96`, and `AAM Warped Texture 96×96`.
3. **Suite B — Class Imbalance Mitigation Study (`VGG-FER CNN 96×96`, 5-Fold Subject-Disjoint CV)**:
   - Compares `Unweighted (No Aug)`, `Unweighted + Aug`, `Undersample Neutral (16%) + Aug` (matching Orange balanced workflow), `Class Weights (Balanced) + Aug`, and `Oversample Minority + Smooth CW + Aug`.
4. **Suite D — Stratified 5-Fold CV Benchmark**:
   - Evaluates `Mini-Xception (96×96)`, `TL: MobileNetV2 (128×128)`, and `TL: VGG16 (128×128)` under frame-level Stratified 5-fold CV for direct comparison with the Orange AAM+SVM protocol.

---

### Phase 3 (Days 4–5): Gender Recognition (AAM+SVM vs. Keras CNNs)

The AAM+SVM gender baselines are computed in Phase 1 (`results/aam_baselines.json`). Run the full Keras CNN & Transfer Learning gender benchmark (`n = 920`, 123 subjects, using official labels from `src/cohn_kanade_gender_update.py`):

```bash
python src/run_cnn_gender.py
```

`src/run_cnn_gender.py` runs 3 experimental suites and saves checkpoints incrementally to `results/cnn_gender_results.json`:

1. **Suite G1 — Spatial Context Ablation (`TL: MobileNetV2`, 5-Fold Subject-Disjoint CV)**:
   - Evaluates how much facial/head context drives gender cues: `AAM Warped Texture (96×96)`, `Tight Landmark Crop (96×96)`, `Face+Margin Crop (128×128)`, and `Head+Hair Context (128×128)`.
2. **Suite G2a & G2b — Architecture & Transfer Learning Benchmark (5-Fold Subject-Disjoint CV with inner subject-disjoint validation)**:
   - **G2a (Inner Face)**: `Mini-Xception`, `TL: MobileNetV2`, `TL: VGG16`, `TL: EfficientNetB0` (fair inner-face comparison against AAM).
   - **G2b (Head+Hair Context)**: `SimpleCNN`, `Levi-Hassner CNN` (Levi & Hassner, 2015), `Mini-Xception`, `TL: MobileNetV2`, `TL: VGG16`, `TL: EfficientNetB0`, `3-CNN Transfer Ensemble`, plus `AAM+LinearSVM` ROC reference on identical folds.
   - Reports both **image-level** metrics and **subject-level aggregated** metrics (averaging predicted probabilities per subject across all 123 subjects).
3. **Suite G3 — Identity-Leakage Quantification (Stratified 5-Fold vs. Subject-Disjoint 5-Fold CV)**:
   - Evaluates `Mini-Xception` and `TL: MobileNetV2` under frame-level Stratified CV to measure the artificial accuracy inflation caused when frames of the same person appear in both train and test splits.

---

## 6. Evaluation Protocol & Verified Baseline Metrics

To ensure fair comparison across Orange Data Mining, scikit-learn, and Keras CNNs (Slide 64), every experiment logs identical metrics (`Accuracy / CA`, `Balanced Accuracy`, `Macro F1`, `Weighted F1`, per-class precision/recall/F1, normalized confusion matrices, and `ROC-AUC` for binary gender). Because Cohn-Kanade has severe emotion imbalance (65.74% Neutral) and multiple frames per subject, **Subject-Disjoint 5-fold Cross-Validation (`StratifiedGroupKFold`)** together with **Balanced Accuracy** and **Macro F1** is the primary generalization benchmark.

Reference baseline results produced by `python src/run_aam_baselines.py` (`results/aam_baselines.json`):

| Task & Protocol | Model (AAM 187 features: 32 shape + 155 texture) | Accuracy / CA | Balanced Acc | Macro F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Emotion — Orange 2-Fold Stratified (`n=902`) | Orange Linear SVM (`C=1`) | 93.90% | — | 0.8575 | — |
| Emotion — Orange 5-Fold Stratified (`n=902`) | Orange Linear SVM (`C=1`) | 95.90% | — | 0.8985 | — |
| Emotion — Orange Balanced 2-Fold (`n=404`, 16% Neutral) | Orange Linear SVM (`C=1`) | 86.39% | — | 0.8349 | — |
| Emotion — 5-Fold Stratified (`n=902`) | scikit-learn Linear SVM (`C=1`) | 95.68% | 86.51% | 0.8954 | — |
| Emotion — **5-Fold Subject-Disjoint** (`n=902`) | scikit-learn Linear SVM (`C=1`) | 95.12% | 87.37% | 0.8967 | — |
| Subject ID — Orange 2-Fold Stratified (`n=920`, 123 classes) | Orange Linear SVM (`C=1`) | 98.91% | — | 0.9843 | — |
| Gender — 5-Fold Stratified (leaky, `n=920`) | scikit-learn Linear SVM (`C=1`) | 97.93% | 97.86% | 0.9766 | 0.9949 |
| Gender — **5-Fold Subject-Disjoint** (`n=920`, 123 subjects) | scikit-learn Linear SVM (`C=1`) | 86.96% | 83.75% | 0.8469 | 0.9107 |

Notice the **10.97 percentage-point drop** on Gender when switching from Stratified CV (97.93%) to Subject-Disjoint CV (86.96%), directly explained by the 98.91% Subject-ID classification accuracy of AAM features.

---

## 7. Hardware, Runtime & Troubleshooting Notes

- **GPU Acceleration**: A CUDA-capable NVIDIA GPU (8 GB+ VRAM recommended) accelerates `run_cnn_emotion.py` and `run_cnn_gender.py` dramatically (~15–25 minutes total on an RTX 4060 Laptop GPU vs. several hours on CPU). Both scripts automatically enable `tf.config.experimental.set_memory_growth`.
- **First-Run ImageNet Weights Download**: `MobileNetV2`, `VGG16`, and `EfficientNetB0` download pretrained ImageNet weights into `~/.keras/models/` on first execution. Ensure internet access on the first run (or pre-cache `~/.keras/models/` before running offline).
- **Headless Servers (No X11 / Display)**:
  - Pass `--save_dir <dir>` to `src/aam_pca_test.py` and `--save_figs` to `src/cnn_emotion.py`.
  - `src/run_aam_baselines.py`, `src/run_cnn_emotion.py`, and `src/run_cnn_gender.py` are fully headless.
  - Only `src/shape.py`, `src/shape_list.py`, `src/aam_model_viewer.py`, and `orange-canvas` require a graphical display.
- **Note on Re-running `run_cnn_emotion.py` / `run_cnn_gender.py`**: Both scripts save JSON checkpoints incrementally during a run, but start a fresh `results` dictionary when launched from the command line. Back up existing `results/cnn_*_results.json` files before re-running if you want to preserve prior runs.

---

## 8. Key Literature References

- **Cootes, T. F., Edwards, G. J., & Taylor, C. J. (1998).** *Active Appearance Models.* ECCV 1998 (in `data_folder/`).
- **Edwards, G. J., Cootes, T. F., & Taylor, C. J. (1998).** *Face Recognition Using Active Appearance Models.* ECCV 1998 (in `data_folder/`).
- **Lucey, P., Cohn, J. F., Kanade, T., Saragih, J., Ambadar, Z., & Matthews, I. (2010).** *The Extended Cohn-Kanade Dataset (CK+): A complete dataset for action unit and emotion-specified expression.* CVPRW 2010.
- **Simonyan, K., & Zisserman, A. (2015).** *Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG).* ICLR 2015.
- **Levi, G., & Hassner, T. (2015).** *Age and Gender Classification Using Convolutional Neural Networks.* CVPRW 2015.
- **Khorrami, P., Paine, T., & Huang, T. (2015).** *Do Deep Neural Networks Learn Facial Action Units?* ICCVW 2015.
- **Arriaga, O., Valdenegro-Toro, M., & Plöger, P. (2017).** *Real-time Convolutional Neural Networks for Emotion and Gender Classification (Mini-Xception).* arXiv:1710.07557.
- **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- **Tan, M., & Le, Q. V. (2019).** *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
