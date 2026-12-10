# Methodology

## Workflow

```
Load & check data → Standardize → KNN classifier → Cross-validation → Test evaluation
```

## 1. Exploration

Load the files, inspect shapes, show a few rows, compute descriptive statistics, and plot the class distribution to see whether classes are balanced.

## 2. Preprocessing

- Check that `X` and `y` have the same number of rows.
- Look for missing values.
- Inspect duplicates, but do **not** remove them automatically: identical observations can be legitimate.
- Keep the train and test sets separate for the whole workflow.

## 3. Standardization and leakage prevention

KNN relies on distances, so features must be on comparable scales. `StandardScaler` is used inside a scikit-learn `Pipeline`:

- During cross-validation, the scaler is fitted on the training part of each fold only, then applied to the matching validation fold.
- The test set is never used to compute means or standard deviations.

## 4. Baseline model

`K = 5`, uniform weights, Euclidean distance. This is the reference point for the tuned configurations.

## 5. Hyperparameter search

`GridSearchCV` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and accuracy as the scoring metric.

| Parameter | Values |
|---|---|
| `n_neighbors` | 3, 5, 7, 9, 11, 15, 21 |
| `weights` | `uniform`, `distance` |
| `metric` | `euclidean`, `manhattan` |

7 × 2 × 2 = **28 configurations**, 28 × 5 = **140 fits**. The best mean CV accuracy wins. The fixed seed makes the folds reproducible, and shuffling avoids folds built from sorted data.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import joblib

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])

param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
search.fit(X_train, y_train)

joblib.dump(search.best_estimator_, "models/knn_pipeline.joblib")
```

## 6. Final evaluation

The saved pipeline is applied once to the test set. See [RESULTS.md](RESULTS.md) for metrics.

## Code organization

| Module | Role |
|---|---|
| `src/preprocessing.py` | Load and check data |
| `src/train.py` | Build pipeline, cross-validate, search, save model |
| `src/evaluate.py` | Load model, predict on test, compute metrics and plots |

## Known methodological limit

Windows overlap by 50 % and each volunteer contributes many observations. In plain stratified CV, neighboring windows from the same person can fall in both the training and validation folds. CV accuracy can then be more optimistic than test accuracy, where participants are new. A `GroupKFold` using `subject_train.txt` as groups would reduce this gap.