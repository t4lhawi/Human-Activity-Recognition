# Methodology

## Workflow

```mermaid
flowchart LR
    A[Load &<br/>check data] --> B[Standardize]
    B --> C[KNN<br/>classifier]
    C --> D[Cross-validation<br/>by volunteer]
    D --> E[Test<br/>evaluation]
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
- Because the scaler lives inside the pipeline, the model is trained on the **raw** features (`X_train.txt`). The saved pipeline must therefore also receive **raw** test data, never the already-standardized arrays written by `preprocessing.py`; otherwise the standardization would be applied twice.

## 4. Baseline model

`K = 5`, uniform weights, Euclidean distance. This is the reference point for the tuned configurations.

A sweep over `K = 1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71, 101` (uniform weights, Euclidean distance) shows how accuracy evolves with `K`. The range goes well beyond the values searched in step 6 so that the curve can be seen to level off or decline rather than stopping at the edge of the range.

## 5. Cross-validation by volunteer

All cross-validation (baseline, `K` sweep, grid search) uses `GroupKFold(n_splits=5)` with the volunteer ID (`subject_train.txt`) as the group:

- All observations of one volunteer fall in the same fold.
- This matters because windows overlap by 50 % and each volunteer contributes many near-identical observations. With a plain (stratified or shuffled) split, neighboring windows of the same person would land in both the training and validation folds, and the model would be validated on people it has already seen. CV accuracy would then be over-optimistic.
- With `GroupKFold`, each validation fold contains only unseen volunteers, which matches the situation of the official test set.
- The training set has 21 volunteers, so each fold holds 4 or 5 of them. `GroupKFold` is deterministic, so no seed is needed.

## 6. Hyperparameter search

`GridSearchCV` with the grouped cross-validation above and accuracy as the scoring metric.

| Parameter | Values |
|---|---|
| `n_neighbors` | 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71 |
| `weights` | `uniform`, `distance` |
| `metric` | `euclidean`, `manhattan` |

11 × 2 × 2 = **44 configurations**, 44 × 5 = **220 fits**. The best mean CV accuracy wins.

After the search, the code checks that the best `n_neighbors` is not at the edge of the grid. A best value at the edge means the true optimum may lie outside the tested range, and the grid should be widened before drawing conclusions. (An earlier version of this project searched `K` only up to 21 and selected exactly 21, which is why the grid was extended.)

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
import joblib

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])

param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

cv = GroupKFold(n_splits=5)
search = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
search.fit(X_train, y_train, groups=subject_train)

joblib.dump(search.best_estimator_, "models/knn_model.joblib")
```

## 7. Final evaluation

The saved pipeline is applied once to the raw test set. The test set must not guide any choice of model or hyperparameters. See [RESULTS.md](RESULTS.md) for metrics.

## Code organization

| Module | Role |
|---|---|
| `src/preprocessing.py` | Load and check data (shared helpers `load_split`, `ACTIVITY_LABELS`); standardize and save the prepared arrays and `scaler.joblib` for standalone use |
| `src/train.py` | Build pipeline, cross-validate by volunteer, search, save model |
| `src/evaluate.py` | Load model, predict on raw test data, compute metrics and plots |

The notebooks in `notebooks/` follow the same steps. `train.py` and `evaluate.py` do not read the files written by `preprocessing.py`: the pipeline standardizes raw data itself.

## Remaining methodological limits

- **Few volunteers.** With 21 training volunteers and 5 folds, each fold contains only 4 or 5 people, so fold scores vary noticeably. Differences between the best configurations are often smaller than that variation and should not be over-interpreted.
- **Grid boundaries.** Any grid search only finds the best value within the range it was given; check that the selected values are not at the edge.
- **Single test split.** The test set gives one estimate from 9 held-out volunteers, without a confidence interval.
