<div align="center">

# Human Activity Recognition with K-Nearest Neighbors

**Classifying six physical activities from smartphone inertial sensor data**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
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
- **[Objectives](#objectives)**
- **[Dataset](#dataset)**
- **[Methodology](#methodology)**
- **[Project Structure](#project-structure)**
- **[Getting Started](#getting-started)**
- **[Usage](#usage)**
- **[Results](#results)**
- **[Technologies](#technologies)**
- **[Academic Context](#academic-context)**
- **[Authors](#authors)**
- **[References](#references)**
- **[License](#license)**


---

## Overview

Human Activity Recognition (HAR) is the task of identifying the physical activity a person is performing from data captured by wearable or mobile sensors. It underpins applications in healthcare monitoring, fitness tracking, and context-aware computing.

This project builds a supervised classifier that recognizes six everyday activities from accelerometer and gyroscope signals recorded by a smartphone. It uses the **K-Nearest Neighbors (KNN)** algorithm and the **UCI Human Activity Recognition Using Smartphones** dataset, covering the full workflow: data exploration, preprocessing, feature scaling, hyperparameter tuning, and evaluation.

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

| Property | Value |
|---|---|
| Participants | 30 volunteers |
| Sensors | Smartphone accelerometer and gyroscope |
| Sampling frequency | 50 Hz |
| Total observations | 10,299 |
| Features | 561 |
| Activity classes | 6 |

### Activity Classes

| Label | Activity |
|:---:|---|
| 1 | Walking |
| 2 | Walking upstairs |
| 3 | Walking downstairs |
| 4 | Sitting |
| 5 | Standing |
| 6 | Laying |

> **Note:** The dataset ships with a predefined train/test split. This split is preserved throughout development and evaluation to ensure results are comparable with published work.

## Methodology

| Step | Stage | Description |
|:---:|---|---|
| 1 | Dataset understanding | Examine the dataset structure, features, labels, and activity classes. |
| 2 | Exploratory data analysis | Analyze feature distributions and class frequencies. |
| 3 | Data preprocessing | Load the predefined training and testing sets and prepare the features. |
| 4 | Feature scaling | Standardize features so each contributes appropriately to distance calculations. |
| 5 | Model development | Implement the KNN classifier. |
| 6 | Hyperparameter optimization | Study the impact of different values of `K` on performance. |
| 7 | Model evaluation | Assess the model with accuracy, precision, recall, F1-score, and a confusion matrix. |
| 8 | Discussion | Interpret findings and identify potential improvements. |

## Visualisation du KNN

Le KNN classe un nouvel échantillon en cherchant ses `K` plus proches voisins dans l’ensemble d’entraînement, puis en retenant l’étiquette majoritaire. L’animation ci-dessous montre les voisins d’un échantillon de test lorsque `K` augmente (projection ACP, uniquement pour l’affichage).

<div align="center">
  <img src="assets/knn_visualization.gif" width="700" alt="Visualisation de l'algorithme KNN" />
</div>

```mermaid
flowchart LR
    A[Nouvel échantillon] --> B[Calcul des distances à tous les échantillons d'entraînement]
    B --> C[Sélection des K plus proches voisins]
    C --> D[Vote majoritaire sur leurs étiquettes]
    D --> E[Activité prédite]
```

## Project Structure

```text
Human-Activity-Recognition/
├── dataset/
│   ├── train/
│   └── test/
|
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_knn_model_training.ipynb
│   └── 04_model_evaluation.ipynb
|
├── models/
│   └── knn_model.pkl
|
├── results/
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
├── README.md
|
└── requirements.txt
```

| Path | Description |
|---|---|
| `dataset/` | UCI HAR data with the predefined `train/` and `test/` split preserved. |
| `notebooks/` | Numbered notebooks covering exploration, preprocessing, training, and evaluation. |
| `models/` | Trained KNN model and fitted scaler, saved to disk. |
| `results/` | Evaluation outputs: confusion matrix and classification report. |
| `src/` | Reusable scripts for preprocessing, training, and evaluation. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Files and folders excluded from version control. |

## Getting Started

### Prerequisites

- Python 3.9 or later
- `pip` (or `conda`)

### Installation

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

### Dataset Setup

Download the dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and extract it into `dataset/`, keeping the original `train/` and `test/` folders intact.

## Usage

### Option 1: Notebooks (recommended)

Launch Jupyter and run the notebooks in order:

```bash
jupyter notebook
```

1. `01_data_exploration.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_knn_model_training.ipynb`
4. `04_model_evaluation.ipynb`

### Option 2: Scripts

```bash
python src/preprocessing.py
python src/train.py
python src/evaluate.py
```

## Results

The experiments are in progress. Final metrics will be reported here once they are complete.

| Metric | Value |
|---|:---:|
| Best `K` | _TBD_ |
| Accuracy | _TBD_ |
| Macro precision | _TBD_ |
| Macro recall | _TBD_ |
| Macro F1-score | _TBD_ |

Detailed outputs (confusion matrix and classification report) are saved in [`results/`](results/).

## Technologies

| Tool | Purpose |
|---|---|
| [Python](https://www.python.org/) | Core programming language |
| [Jupyter Notebook](https://jupyter.org/) | Interactive experimentation and analysis |
| [NumPy](https://numpy.org/) | Numerical computing |
| [Pandas](https://pandas.pydata.org/) | Data manipulation and analysis |
| [Matplotlib](https://matplotlib.org/) | Data visualization |
| [Seaborn](https://seaborn.pydata.org/) | Statistical visualization |
| [Scikit-learn](https://scikit-learn.org/) | Model implementation and evaluation |

## Academic Context

This project was developed as part of the Computer Engineering program.

| | |
|---|---|
| **Institution** | [National School of Applied Sciences of Oujda (ENSAO)](https://ensao.ump.ma/fr) |
| **University** | [Mohammed First University (UMP)](https://www.ump.ma/) |
| **Program** | Computer Engineering |
| **Supervisor** | Mr. Mohamed Emharref |

## Authors

- **Mohamed Talhaoui**: [@t4lhawi](https://github.com/t4lhawi)
- **Mohamed Hrir**: [@HrirMohamed](https://github.com/HrirMohamed)

## References

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

## License

The dataset is distributed under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Refer to the original [UCI repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) for full licensing and attribution details.
