# Human Activity Recognition using Machine Learning (KNN)

A machine learning project that recognizes human physical activities from smartphone inertial sensor data, using the **K-Nearest Neighbors (KNN)** classification algorithm.

## Project Overview

Human Activity Recognition (HAR) is the task of identifying the physical activities performed by individuals from data collected by sensors.

This project uses accelerometer and gyroscope data from the **UCI Human Activity Recognition Using Smartphones** dataset to build a supervised model that classifies six human activities. The main goal is to understand and implement the KNN algorithm, explore the dataset, preprocess the sensor features, and evaluate the classification performance of the model.

## Objectives

- Understand the fundamentals of supervised machine learning.
- Explore and analyze the UCI HAR dataset.
- Preprocess the data and apply feature scaling.
- Implement a K-Nearest Neighbors (KNN) classifier.
- Optimize hyperparameters, in particular the number of neighbors (`K`).
- Evaluate the model with appropriate classification metrics.
- Interpret and discuss the experimental results.

## Dataset

**UCI Human Activity Recognition Using Smartphones**
Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

| Property | Value |
|---|---|
| Participants | 30 volunteers |
| Sensors | Smartphone accelerometer and gyroscope |
| Sampling frequency | 50 Hz |
| Total observations | 10,299 |
| Number of features | 561 |
| Number of activity classes | 6 |

### Activity Classes

| Label | Activity |
|:---:|---|
| 1 | WALKING |
| 2 | WALKING_UPSTAIRS |
| 3 | WALKING_DOWNSTAIRS |
| 4 | SITTING |
| 5 | STANDING |
| 6 | LAYING |

The dataset is already divided into training and testing sets. This predefined split is preserved throughout model development and evaluation.

## Technologies and Libraries

| Tool | Purpose |
|---|---|
| **Python** | Main programming language |
| **Jupyter Notebook** | Experimentation and analysis environment |
| **NumPy** | Numerical computing |
| **Pandas** | Data manipulation and analysis |
| **Matplotlib** | Data visualization |
| **Seaborn** | Statistical visualization |
| **Scikit-learn** | Machine learning implementation and evaluation |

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
├── README.md
|
├── requirements.txt
|
└── .gitignore
```

| Folder / File | Description |
|---|---|
| `dataset/` | UCI HAR data, with the predefined `train/` and `test/` split preserved |
| `notebooks/` | Numbered notebooks covering exploration, preprocessing, KNN training, and evaluation |
| `models/` | Trained KNN model (and scaler) saved to disk |
| `results/` | Evaluation outputs: confusion matrix and classification report |
| `src/` | Reusable scripts for preprocessing, training, and evaluation |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Files and folders excluded from version control |

## Methodology

1. **Dataset understanding:** explore the structure of the dataset, its features, labels, and activity classes.
2. **Exploratory data analysis:** analyze feature distributions and activity frequencies.
3. **Data preprocessing:** load the predefined training and testing sets and prepare the features.
4. **Feature scaling:** standardize the features so that each one contributes appropriately to distance calculations.
5. **Model development:** implement the K-Nearest Neighbors classifier.
6. **Hyperparameter optimization:** study the impact of different values of `K` on model performance.
7. **Model evaluation:** assess the classifier using accuracy, precision, recall, F1-score, and a confusion matrix.
8. **Results and discussion:** interpret the findings and identify potential improvements.

## Expected Outcome

The project aims to develop and evaluate a KNN-based classifier that recognizes six human physical activities from smartphone sensor features. The final results will be documented once the experiments are complete.

## Academic Information

| | |
|---|---|
| **Institution** | École Nationale des Sciences Appliquées d'Oujda (ENSAO) |
| **University** | Université Mohammed Premier |
| **Program** | Génie des Systèmes Embarqués, Informatique et Réseaux (GSEIR) |
| **Supervisor** | M. Mohamed Emharref |
| **Contributors** | Mohamed Talhaoui, Mohamed Hrir |

## References

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

## License

The dataset is distributed under the **CC BY 4.0** license. Refer to the original UCI repository for licensing and attribution details.

---

*This repository is an academic machine learning project developed at ENSAO.*