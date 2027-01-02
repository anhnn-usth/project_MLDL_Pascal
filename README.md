# Facial expression and gender recognition on Cohn-Kanade

We compare CNNs (Keras) with two baselines: the AAM + SVM given by the lecturer, and the AAM built as in the
original papers (Cootes et al. and Edwards et al., 1998). There are two tasks:

- **emotion**: 7 classes, 902 faces (18 faces with an unused label are left out)
- **gender**: 2 classes, 920 faces

There are 123 people. The classifiers are always tested on people they were not trained on.

## Install

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

On Linux with an NVIDIA GPU, `environment.yml` gives the same tools with conda.

Download the course data from Moodle into `data_folder/` and unzip it. The images come in several parts:

```bash
cd data_folder
cat for_usth_students_data_reduced.zip.00* > data.zip && unzip data.zip
unzip for_usth_students_source_code.zip -d for_usth_students_source_code
cd ..
```

The images must end up in `data_folder/cohn-kanade-organised/`.

## Run

```bash
# 1. Baseline: build the AAM, write its parameters to a table, then classify them with an SVM
uv run python src/aam_pca_train.py data_folder/cohn-kanade-organised -O results/ck_aam_98.pkl
uv run python src/aam_orange_data_builder.py results/ck_aam_98.pkl results/cohn-kanade-organised-aam.tab
uv run python src/svm_baseline.py

# 2. Baseline of the papers (about 15 minutes per task), and a picture of its search
uv run python src/paper_baseline.py emotion
uv run python src/paper_baseline.py gender
uv run python src/aam_paper.py data_folder/cohn-kanade-organised

# 3. CNN: check that it runs, then train on the 5 folds
uv run python src/train_cnn.py emotion vgg --quick
uv run python src/train_cnn.py emotion vgg                      # or simple, or mobilenet
uv run python src/train_cnn.py emotion vgg --no_oversampling    # ignores class imbalance
uv run python src/train_cnn.py gender vgg

# 4. Demo on people the CNN has never seen
uv run python src/demo.py emotion

# Tests
uv run pytest
```

Step 1 is needed on each machine before using the AAM scripts: the `.pkl` file stores the path of every image.
`svm_baseline.py` only needs the `.tab` file, which is already in `results/`.

## Scripts

From the lecturer (bugs fixed):

| Script | What it does |
|---|---|
| `shape.py` | Shows a random face with its 68 landmarks |
| `shape_list.py` | Shows the landmarks of all faces, before and after Procrustes alignment |
| `aam_pca_train.py` | Builds the AAM: one PCA on the shapes, one PCA on the textures (98% of the variance) |
| `aam_pca_test.py` | Shows the AAM components and a face rebuilt with all or only 3 of them |
| `aam_model_viewer.py` | Window with sliders to change the AAM parameters and see the face change |
| `aam_orange_data_builder.py` | Writes the AAM parameters of each face to a `.tab` file for Orange |
| `cnn_emotion.py` | Lecturer's CNN example: one train/test split, training curves and confusion matrix |

`procrustes.py`, `aam_base.py` and `aam_pca.py` are modules used by these scripts.

Written for the project:

| Script | What it does |
|---|---|
| `svm_baseline.py` | Linear SVM on the parameters of the lecturer's AAM, for emotion and gender |
| `aam_paper.py` | AAM of the paper; as a script, shows its search on people it has never seen |
| `paper_baseline.py` | LDA and linear SVM on the parameters of the AAM of the paper |
| `train_cnn.py` | Trains and evaluates one CNN on one task |
| `demo.py` | Shows predictions on faces of people the CNN has never seen |

`evaluation.py` holds the folds and metrics shared by the SVM and the CNNs. `cnn_models.py` holds the three CNNs.

The lecturer's scripts take the data folder or the AAM file as argument, for example:

```bash
uv run python src/shape_list.py data_folder/cohn-kanade-organised
uv run python src/aam_model_viewer.py results/ck_aam_98.pkl
uv run python src/cnn_emotion.py data_folder/cohn-kanade-organised -O results/cnn_emotion -E 20
```

To try the classification in Orange, run `uv run orange-canvas`, open
`data_folder/for_usth_students_source_code/cohn-kanade-organised-aam-emotion.ows` and load the `.tab` file.

In `results/`, `aam_baselines.json`, `cnn_emotion_results.json` and `aam_warped_textures.npz` come from an earlier version of the code.

## Results

5-fold cross-validation, same folds and same metrics for every model.
Two thirds of the faces are Neutral, so accuracy alone is misleading: always answering Neutral already gives 65.7%.
Balanced accuracy and macro F1 give the same importance to every class.

**Emotion**

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| AAM of the lecturer + SVM | 95.7% | 88.3% | 0.909 |
| AAM of the paper + LDA | 95.9% | 91.4% | 0.909 |
| AAM of the paper + SVM | 94.0% | 86.1% | 0.874 |
| AAM of the paper, search + LDA | 90.0% | 86.2% | 0.824 |
| AAM of the paper, search + SVM | 90.2% | 82.3% | 0.809 |
| Simple CNN | 93.0% | 82.0% | 0.839 |
| VGG-style CNN | 92.0% | 84.8% | 0.841 |
| VGG-style CNN, no oversampling | 91.0% | 72.3% | 0.733 |
| MobileNetV2 (transfer learning) | 90.5% | 76.2% | 0.763 |

**Gender**

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| AAM of the lecturer + SVM | 84.0% | 79.5% | 0.809 |
| AAM of the paper + LDA | 91.6% | 91.0% | 0.906 |
| AAM of the paper + SVM | 90.1% | 87.3% | 0.884 |
| AAM of the paper, search + LDA | 86.0% | 85.0% | 0.843 |
| AAM of the paper, search + SVM | 84.5% | 82.0% | 0.822 |
| Simple CNN | 88.2% | 85.7% | 0.863 |
| VGG-style CNN | 87.4% | 85.5% | 0.856 |
| MobileNetV2 (transfer learning) | 86.5% | 85.5% | 0.849 |

- The AAM with a linear classifier stays the best method. On emotion, the AAM of the lecturer and the AAM of the paper are equal.
  On gender, the AAM of the paper is the best model.
- When the AAM only gets the eyes and has to find the face by itself (search), its scores drop to about those of the CNNs.
- Class imbalance: repeating the images of the rare emotions raises the macro F1 of the VGG-style CNN from 0.733 to 0.841.
- Transfer learning does not help here: MobileNetV2 reaches 99% on the training faces but less than the small CNNs on new people.
- The AAM rows without search need the 68 landmarks of each face. The CNNs only need them to crop the face.
- Each model was trained once per fold and there are few people, so a difference of a few points is not significant.
  For example, correcting the gender label of one person, which also changes the folds, moved the lecturer's SVM by 3 points.

The lecturer's AAM is built once on all the faces, test people included (without their labels), as in the original code.
The AAM of the paper and the CNNs never see the test people.

### The AAM of the paper

| Step | Lecturer | Paper |
|---|:---:|:---:|
| PCA on the aligned landmarks (equation 1) | yes | yes |
| Grey-level normalisation against lighting (equations 2 and 3) | no | yes |
| PCA on the grey levels in the mean shape (equation 4) | yes | yes |
| Weights between shape and grey levels, then combined PCA (equations 5 and 6) | no | yes |
| Learn to correct the parameters, search at 3 resolutions (section 3) | no | yes |
| Classifier | linear SVM | LDA (Edwards et al.) |

- **landmarks**: the 68 landmarks of the face are given. **search**: only the eyes are given, the AAM finds the rest.
- The paper uses plain linear regression to learn the corrections. We have more pixels than examples, so we use ridge regression.
- The papers use other faces (400 images, 122 landmarks), so their scores cannot be compared directly with ours.

On people never seen in training, the search ends at 5.2 pixels from the landmarks (median), and 84% of the searches end below
7.5 pixels, the limit used in the paper. The paper reports 81%, but starting further from the face than we do.

## Bugs fixed in the lecturer's code

Each fix is marked `# FIX` in the code. `aam_base.py`, `aam_pca.py`, `aam_pca_train.py` and `aam_pca_test.py` are unchanged.

| File | Bug |
|---|---|
| `cnn_emotion.py` | `main()` used the abstract class, so the script stopped with `NotImplementedError` |
| | The network was a single `Dense` layer on the image: its output did not match the labels |
| | The augmentation layers were built but never used |
| | `MinMaxScaler` was fitted on train and test images together (data leakage) |
| | The random split put the same people in train and test |
| | The augmentation moved the eyes or the mouth out of the image, so the network only predicted Neutral |
| | Adadelta barely learns with the default learning rate of Keras 3 |
| | The normalized confusion matrix was drawn with the colors of the raw counts |
| | The output folder was not created; the confusion matrices were never displayed |
| `procrustes.py` | Crash when Y has fewer dimensions than X; the docstring gave the transform in the wrong direction |
| `shape.py` | Crash when a title is displayed; `frame_id` was never stored |
| `shape_list.py` | `save()` crashed without a file name; `load()` accepted any type of object |
| | Random sampling could pick the same face several times; file order depended on the machine |
| `aam_orange_data_builder.py` | Crash with fewer than 16 faces; the figure was never displayed |
| `aam_model_viewer.py` | The Reset button did nothing with PyQt6; the viewer could not be imported from another file |

## References

- T. F. Cootes, G. J. Edwards, C. J. Taylor. *Active Appearance Models*. ECCV 1998.
- G. J. Edwards, T. F. Cootes, C. J. Taylor. *Face Recognition Using Active Appearance Models*. ECCV 1998.
- K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR 2015.
- M. Sandler et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018.
