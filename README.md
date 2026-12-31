# Facial expression and gender recognition on Cohn-Kanade

We compare CNNs (Keras) with the baseline given by the lecturer, AAM + SVM, on two tasks:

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

# 2. CNN: check that it runs, then train on the 5 folds
uv run python src/train_cnn.py emotion vgg --quick
uv run python src/train_cnn.py emotion vgg                      # or simple, or mobilenet
uv run python src/train_cnn.py emotion vgg --no_oversampling    # ignores class imbalance
uv run python src/train_cnn.py gender vgg

# 3. Demo on people the CNN has never seen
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
| `svm_baseline.py` | Linear SVM on the AAM parameters, for emotion and gender |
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
| AAM + linear SVM (baseline) | 95.7% | 88.3% | 0.909 |
| Simple CNN | 93.0% | 82.0% | 0.839 |
| VGG-style CNN | 92.0% | 84.8% | 0.841 |
| VGG-style CNN, no oversampling | 91.0% | 72.3% | 0.733 |
| MobileNetV2 (transfer learning) | 90.5% | 76.2% | 0.763 |

**Gender**

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| AAM + linear SVM (baseline) | 87.0% | 83.7% | 0.847 |
| Simple CNN | 86.6% | 83.5% | 0.844 |
| VGG-style CNN | 85.2% | 84.5% | 0.836 |
| MobileNetV2 (transfer learning) | 84.8% | 81.1% | 0.821 |

- The SVM on AAM parameters stays the best model on emotion. On gender, the SVM and the simple CNN are almost equal.
- Class imbalance: repeating the images of the rare emotions raises the macro F1 of the VGG-style CNN from 0.733 to 0.841.
- Transfer learning does not help here: MobileNetV2 reaches 99% on the training faces but less than the small CNNs on new people.
- The AAM needs the 68 landmarks of each face. The CNNs only need them to crop the face.
- Each model was trained once per fold. Differences of one or two points are not significant with so few faces.

The AAM is built once on all the faces, test people included (without their labels), as in the lecturer's code.
This may help the SVM a little. The CNNs never see the test people.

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
