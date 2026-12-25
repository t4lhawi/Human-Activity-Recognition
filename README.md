<h4 align="center">

[English](README.md) | [Français](README.fr.md)

</h4>

---

<div align="center">

# Human Activity Recognition with K-Nearest Neighbors

**Classifying Six Physical Activities From Smartphone Inertial Sensor Data**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test%20accuracy-90.5%25-2ea44f)
![Dataset License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)

</div>

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/20808db8-1705-4715-9668-7f7cd2ef1ef2"
       width="1000" alt="Human Activity Recognition with KNN" />
</div>

---

## Table of Contents

- **[Overview](#overview)**
- **[Key Results](#key-results)**
- **[Objectives](#objectives)**
- **[Dataset](#dataset)**
- **[Methodology](#methodology)**
- **[KNN Visualization](#knn-visualization)**
- **[Project Structure](#project-structure)**
- **[Getting Started](#getting-started)**
- **[Usage](#usage)**
- **[Results](#results)**
- **[Limitations and Future Work](#limitations-and-future-work)**
- **[Documentation](#documentation)**
- **[Technologies](#technologies)**
- **[Academic Context](#academic-context)**
- **[Authors](#authors)**
- **[References](#references)**
- **[License](#license)**

---

## Overview

Human Activity Recognition (HAR) is the task of identifying the physical activity a person is performing from data captured by wearable or mobile sensors. It underpins applications in healthcare monitoring, fitness tracking, and context-aware computing.

This project builds a supervised classifier that recognizes six everyday activities from accelerometer and gyroscope signals recorded by a smartphone. It uses the **K-Nearest Neighbors (KNN)** algorithm and the **UCI Human Activity Recognition Using Smartphones** dataset, covering the full workflow: data exploration, preprocessing, feature scaling, hyperparameter tuning, and evaluation.

## Key Results

<div align="center">
  
| Metric (test set, 2,947 samples) | Value |
|---|:---:|
| Accuracy | **90.5 %** |
| Macro F1-score | 0.901 |
| Best-recognized activity | Laying (F1 = 0.992) |
| Hardest activity | Walking downstairs (recall = 0.733) |

</div>

The model recognizes postures and flat walking very well. Most errors occur between **sitting and standing** and between the **three walking activities**. See [Results](#results) for the full breakdown.

## Objectives

- Understand the fundamentals of supervised machine learning.
- Explore and analyze the UCI HAR dataset.
- Preprocess the data and apply feature scaling.
- Implement a KNN classifier.
- Optimize hyperparameters, in particular the number of neighbors (`K`).
- Evaluate the model using appropriate classification metrics.
- Interpret and discuss the experimental results.

## Dataset

**[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)**

<div align="center">
  
| Property | Value |
|---|---|
| Participants | 30 volunteers (smartphone worn at the waist) |
| Sensors | Accelerometer and gyroscope |
| Sampling frequency | 50 Hz |
| Signal windows | 2.56 s (128 readings), 50 % overlap |
| Features | 561 (pre-extracted time- and frequency-domain statistics) |
| Observations | 10,299 (7,352 train / 2,947 test) |
| Activity classes | 6 |

</div>

### Activity Classes

<div align="center">

| Label | Activity | Activity (French) | Nature |
|:---:|---|---|---|
| 1 | Walking | Marche | Dynamic |
| 2 | Walking upstairs | Montée d'escaliers | Dynamic |
| 3 | Walking downstairs | Descente d'escaliers | Dynamic |
| 4 | Sitting | Assis | Static |
| 5 | Standing | Debout | Static |
| 6 | Laying | Allongé | Static |

</div>

> **Note:** The dataset ships with a predefined train/test split, made **by volunteer**: test participants never appear in the training set. This split is preserved throughout development and evaluation, so results are comparable with published work and measure generalization to *new people*. More details in [`docs/DATASET.md`](docs/DATASET.md).

## Methodology

<div align="center">

| Step | Stage | Description |
|:---:|---|---|
| 1 | Dataset understanding | Examine the dataset structure, features, labels, and activity classes. |
| 2 | Exploratory data analysis | Analyze feature distributions and class frequencies. |
| 3 | Data preprocessing | Load the predefined training and testing sets, check shapes, missing values, and duplicates. |
| 4 | Feature scaling | Standardize features (`StandardScaler`) so each contributes appropriately to distance calculations. |
| 5 | Model development | Implement a baseline KNN classifier (`K=5`, uniform weights, Euclidean distance). |
| 6 | Hyperparameter optimization | `GridSearchCV` with 5-fold cross-validation **grouped by volunteer** (`GroupKFold`) over 44 configurations (220 fits). |
| 7 | Model evaluation | Assess the model with accuracy, precision, recall, F1-score, and a confusion matrix. |
| 8 | Discussion | Interpret findings and identify potential improvements. |

</div>

The scaler and the classifier are chained in a single scikit-learn `Pipeline`, so the scaler is fitted only on the training part of each cross-validation fold. Folds are built with `GroupKFold` on the volunteer ID, so validation folds contain only volunteers unseen during training, as the test set does. The test set never influences scaling or model selection (**no data leakage**).

Search space:

<div align="center">

| Parameter | Values |
|---|---|
| `n_neighbors` | 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71 |
| `weights` | `uniform`, `distance` |
| `metric` | `euclidean`, `manhattan` |

</div>

Full details in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## KNN Visualization

KNN classifies a new sample by finding its `K` nearest neighbors in the training set and taking the majority label. The animation below shows the neighbors of a test sample as `K` increases (PCA projection, for display only).

<div align="center">
  <img src="assets/knn_visualization.gif" width="700" alt="KNN algorithm visualization" />
</div>

## Project Structure

```text
Human-Activity-Recognition/
├── assets/
│   └── knn_visualization.gif
|
├── dataset/
│   ├── train/
│   ├── test/
│   └── processed/
|
├── docs/
│   ├── DATASET.md
│   ├── METHODOLOGY.md
│   └── RESULTS.md
|
├── reports/
│   ├── HAR_KNN_report.pdf
│   └── HAR_KNN_presentation.pdf
|
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_knn_model_training.ipynb
│   └── 04_model_evaluation.ipynb
|
├── models/
│   ├── knn_model.joblib
│   └── scaler.joblib
|
├── results/
│   ├── accuracy_per_subject.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
|
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
|
├── .gitignore
|
├── README.md       ← English
├── README.fr.md    ← French
|
└── requirements.txt
```

| Path | Description |
|---|---|
| `assets/` | Images and animations used in the documentation. |
| `dataset/` | UCI HAR data with the predefined `train/` and `test/` split preserved. `processed/` holds the standardized arrays generated by `preprocessing.py` (not tracked by Git). |
| `docs/` | Extended documentation: dataset, methodology, results. |
| `notebooks/` | Numbered notebooks covering exploration, preprocessing, training, and evaluation. |
| `models/` | `knn_model.joblib`: trained pipeline (standard scaler + KNN). `scaler.joblib`: standalone scaler. Both saved with Joblib. |
| `results/` | Evaluation outputs: confusion matrix and classification report. |
| `src/` | Reusable scripts for preprocessing, training, and evaluation. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Files and folders excluded from version control. |

## Getting Started

Choose how you want to run the project.

### Option A: Google Colab (no installation)

Nothing to install: you only need a Google account. Click a badge, then **Runtime → Run all**.

<div align="center">

| Notebook | Open |
|---|---|
| **01 Data exploration** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/01_data_exploration.ipynb) |
| **02 Data preprocessing** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/02_data_preprocessing.ipynb) |
| **03 KNN model training** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/03_knn_model_training.ipynb) |
| **04 Model evaluation** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/04_model_evaluation.ipynb) |

</div>

> The first cell of each notebook clones the repository and downloads the dataset automatically. Run the notebooks in order, within the same session.

### Option B: Run locally

#### Prerequisites

- Python 3.9 or later
- `pip` (or `conda`)

#### Installation

```bash
# 1. Clone the repository
git clone https://github.com/t4lhawi/Human-Activity-Recognition.git
cd Human-Activity-Recognition

# 2. (Recommended) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

#### Dataset Setup

Download the dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and extract it into `dataset/`, keeping the original `train/` and `test/` folders intact.

## Usage

> On Google Colab, just open the notebooks (Option A above). This section is for local runs.

### Notebooks (recommended)

Launch Jupyter and run the notebooks in order:

```bash
jupyter notebook
```

1. `01_data_exploration.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_knn_model_training.ipynb`
4. `04_model_evaluation.ipynb`

### Scripts

```bash
python src/preprocessing.py   # check the data, save standardized arrays + scaler (optional: not needed by the next two scripts)
python src/train.py           # grouped cross-validation, grid search, save the pipeline
python src/evaluate.py        # test-set metrics + confusion matrix
```

## Results

Evaluation on the official test set (2,947 observations from volunteers unseen during training).

<div align="center">
  <img src="results/confusion_matrix.png" width="900" alt="Confusion matrix of the KNN model on the test set" />
</div>

### Overall metrics

<div align="center">

| Metric | Value |
|---|:---:|
| Accuracy | 0.905 |
| Macro precision | 0.916 |
| Macro recall | 0.899 |
| Macro F1-score | 0.901 |
| Weighted F1-score | 0.904 |

</div>

### Per-class metrics

<div align="center">

| Activity | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|:---:|
| Walking | 0.846 | 0.994 | 0.914 | 496 |
| Walking upstairs | 0.873 | 0.917 | 0.894 | 471 |
| Walking downstairs | 0.990 | 0.733 | 0.843 | 420 |
| Sitting | 0.953 | 0.788 | 0.863 | 491 |
| Standing | 0.834 | 0.976 | 0.899 | 532 |
| Laying | 0.998 | 0.985 | 0.992 | 537 |

</div>

### Selected hyperparameters

<div align="center">

| Parameter | Value |
|---|:---:|
| Best `K` | _21_ |
| Weights | _uniform_ |
| Distance metric | _manhattan_ |
| Mean CV accuracy | _0.895_ |

</div>

> Values from `search.best_params_` and `search.best_score_` (5-fold `GroupKFold` by volunteer).

### Interpretation

- **Laying** is almost perfectly recognized (F1 = 0.992): the phone's orientation relative to gravity is very distinctive.
- **Sitting ↔ standing** is the main static confusion: 101 of 491 sitting samples (20.6 %) are predicted as standing. Both postures produce almost no motion and similar orientation.
- **Walking downstairs** has the lowest recall (0.733): 12.4 % of samples are predicted as walking and 14.3 % as walking upstairs. Precision is high (0.990), so when the model predicts "downstairs" it is almost always right, but it misses many true cases.
- **Dynamic activities** are mostly confused with each other, never with static postures.

Additional detail in [`docs/RESULTS.md`](docs/RESULTS.md).

## Limitations and Future Work

- **Few volunteers.** Cross-validation is grouped by volunteer (`GroupKFold`), which avoids the subject leakage that overlapping windows would otherwise cause. But with only 21 training volunteers, each fold contains 4 or 5 people and fold scores vary noticeably, so small differences between configurations are not meaningful.
- **Search range.** A grid search only finds the best value within the range it is given. The code warns if the selected `K` sits at the edge of the grid.
- Compare KNN with decision trees, random forests, and SVMs.
- Study feature selection or dimensionality reduction (e.g. PCA), which would also speed up KNN prediction.
- Analyze misclassified samples in more depth, especially downstairs and sitting/standing.
- Test on new smartphone recordings, respecting the expected feature format.
- Consider a lightweight model for embedded deployment.

Results depend on the dataset, how it was collected, and the provided features; they do not guarantee identical performance in every real-world situation.

## Documentation

<div align="center">
  
| Document | Content |
|---|---|
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset description, files, split, and feature types |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Pipeline, leakage prevention, cross-validation, hyperparameters |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Metric definitions, full results, confusion analysis |

</div>

## Technologies

<div align="center">

| Tool | Purpose |
|---|---|
| **[Python](https://www.python.org/)** | Core programming language |
| **[Jupyter Notebook](https://jupyter.org/)** | Interactive experimentation and analysis |
| **[NumPy](https://numpy.org/)** | Numerical computing |
| **[Pandas](https://pandas.pydata.org/)** | Data manipulation and analysis |
| **[Matplotlib](https://matplotlib.org/)** | Data visualization |
| **[Seaborn](https://seaborn.pydata.org/)** | Statistical visualization |
| **[Scikit-learn](https://scikit-learn.org/)** | Model implementation and evaluation |
| **[Joblib](https://joblib.readthedocs.io/)** | Model persistence |

</div>

## Academic Context

This project was developed as part of the Electronic Systems, Computer Science, and Network Engineering (Computer Engineering) program (module *Python avancé*, academic year 2026–2027).

<div align="center">

| | |
|---|---|
| **Institution** | [National School of Applied Sciences of Oujda (ENSAO)](https://ensao.ump.ma/fr) |
| **University** | [Mohammed First University (UMP)](https://www.ump.ma/) |
| **Program** | Computer Engineering |
| **Supervisor** | Mr. [Mohamed Emharref](https://www.linkedin.com/in/mohamed-emharraf-45998823/) |

</div>

## Authors

- **Mohamed Talhaoui**: [@t4lhawi](https://github.com/t4lhawi)
- **Mohamed Hrir**: [@HrirMohamed](https://github.com/HrirMohamed)

## References

- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

## License

The dataset is distributed under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Refer to the original [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) for full licensing and attribution details.
