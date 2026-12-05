# Human Activity Recognition using Machine Learning (KNN)

A Machine Learning project focused on recognizing human physical activities using smartphone inertial sensor data and the **K-Nearest Neighbors (KNN)** classification algorithm.

## Project Overview

Human Activity Recognition (HAR) is the process of identifying physical activities performed by individuals using data collected from sensors.

In this project, we use accelerometer and gyroscope data from the **UCI Human Activity Recognition Using Smartphones Dataset** to develop a supervised Machine Learning model capable of classifying six different human activities.

The main objective is to understand and implement the KNN algorithm, explore the dataset, preprocess sensor features, and evaluate the model's classification performance.

## Objectives

- Understand the fundamentals of supervised Machine Learning.
- Explore and analyze the UCI HAR dataset.
- Perform data preprocessing and feature scaling.
- Implement a K-Nearest Neighbors (KNN) classifier.
- Optimize model hyperparameters, particularly the number of neighbors (`K`).
- Evaluate model performance using appropriate classification metrics.
- Interpret and discuss the experimental results.

## Dataset

**UCI Human Activity Recognition Using Smartphones**

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- Participants: 30 volunteers.
- Sensors: Smartphone accelerometer and gyroscope.
- Sampling frequency: 50 Hz.
- Total observations: 10,299.
- Number of features: 561.
- Number of activity classes: 6.

### Activity Classes

| Label | Activity |
|---|---|
| 1 | WALKING |
| 2 | WALKING_UPSTAIRS |
| 3 | WALKING_DOWNSTAIRS |
| 4 | SITTING |
| 5 | STANDING |
| 6 | LAYING |

The dataset is already divided into training and testing sets. We will preserve this predefined split during model development and evaluation.

## Technologies & Libraries

- **Python** – Main programming language.
- **Jupyter Notebook** – Experimentation and analysis environment.
- **NumPy** – Numerical computing.
- **Pandas** – Data manipulation and analysis.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **Scikit-learn** – Machine Learning implementation and evaluation.

## Project Structure

```text
Human-Activity-Recognition/
│
├── data/
│   └── raw/
│       └── Dataset/
│
├── notebooks/
│
├── figures/
│
├── README.md
│
└── requirements.txt
```

## Methodology

The project follows these main steps:

1. **Dataset Understanding:** Explore the dataset structure, features, labels, and activity classes.
2. **Exploratory Data Analysis:** Analyze feature distributions and activity frequencies.
3. **Data Preprocessing:** Load the predefined training and testing sets and prepare the features.
4. **Feature Scaling:** Apply standardization to ensure that features contribute appropriately to distance calculations.
5. **Model Development:** Implement the K-Nearest Neighbors classification algorithm.
6. **Hyperparameter Optimization:** Investigate the impact of different values of `K` on model performance.
7. **Model Evaluation:** Assess the classifier using accuracy, precision, recall, F1-score, and a confusion matrix.
8. **Results and Discussion:** Interpret the findings and identify potential improvements.

## Expected Outcome

The project aims to develop and evaluate a KNN-based classifier capable of recognizing six human physical activities from smartphone sensor features.

The final results will be documented after completing the experiments.

## Academic Information

- **Institution:** École Nationale des Sciences Appliquées d'Oujda (ENSAO)
- **University:** Université Mohammed Premier
- **Program:** Génie des Systèmes Embarqués, Informatique et Réseaux (GSEIR)
- **Supervisor:** M. Mohamed Emharref
- **Project Contributors:**
  - Mohamed Talhaoui
  - Mohamed Hrir

## References

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository.

https://doi.org/10.24432/C54S4K

## License

The dataset is distributed under the **CC BY 4.0** license. Please refer to the original UCI repository for dataset licensing and attribution details.

---

*This repository is an academic Machine Learning project developed at ENSAO.*