"""Entraînement du modèle KNN — Reconnaissance d'activités humaines.

Évalue un premier modèle (k = 5) par validation croisée par volontaire
(GroupKFold), compare plusieurs valeurs de k, puis optimise les
hyperparamètres avec GridSearchCV. Le meilleur pipeline (StandardScaler +
KNN) est sauvegardé dans models/best_knn_model.joblib.

Le pipeline contient son propre StandardScaler : il s'entraîne donc sur les
données BRUTES (X_train.txt), pas sur les données déjà standardisées.
"""

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import MODELS_PATH, load_split

K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]

PARAM_GRID = {
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}


def make_pipeline(**knn_params) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(**knn_params)),
    ])


def baseline_cv(X, y, groups, cv):
    """Validation croisée du modèle de base (k = 5)."""
    model = make_pipeline(n_neighbors=5, weights="uniform", metric="euclidean")
    scores = cross_val_score(model, X, y, cv=cv, groups=groups, scoring="accuracy", n_jobs=-1)
    print("Scores des 5 plis :", scores)
    print(f"Accuracy moyenne  : {scores.mean():.4f}")
    print(f"Écart-type        : {scores.std():.4f}")


def compare_k_values(X, y, groups, cv) -> pd.DataFrame:
    """Compare plusieurs valeurs de k (vote uniforme, distance euclidienne)."""
    mean_scores = []
    for k in K_VALUES:
        model = make_pipeline(n_neighbors=k, weights="uniform", metric="euclidean")
        scores = cross_val_score(model, X, y, cv=cv, groups=groups, scoring="accuracy", n_jobs=-1)
        mean_scores.append(scores.mean())
    return pd.DataFrame({"k": K_VALUES, "accuracy_moyenne": mean_scores})


def grid_search(X, y, groups, cv) -> GridSearchCV:
    """Recherche des meilleurs hyperparamètres avec validation par volontaire."""
    search = GridSearchCV(
        estimator=Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]),
        param_grid=PARAM_GRID,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X, y, groups=groups)
    return search


def main():
    X_train, y_train, subject_train = load_split("train")
    print("Dimensions de X_train :", X_train.shape)
    print("Volontaires dans train :", subject_train.nunique())

    cv = GroupKFold(n_splits=5)

    print("\n=== Modèle de base (k = 5) ===")
    baseline_cv(X_train, y_train, subject_train, cv)

    print("\n=== Comparaison de plusieurs valeurs de k ===")
    print(compare_k_values(X_train, y_train, subject_train, cv).to_string(index=False))

    print("\n=== GridSearchCV ===")
    search = grid_search(X_train, y_train, subject_train, cv)
    print("Meilleurs hyperparamètres :", search.best_params_)
    print(f"Meilleure accuracy moyenne (CV) : {search.best_score_:.4f}")

    cols = [
        "param_knn__n_neighbors", "param_knn__weights", "param_knn__metric",
        "mean_test_score", "std_test_score", "rank_test_score",
    ]
    top = (pd.DataFrame(search.cv_results_)[cols].sort_values("rank_test_score").head(10))
    print("\nTop 10 des combinaisons :")
    print(top.to_string(index=False))

    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    model_file = MODELS_PATH / "best_knn_model.joblib"
    joblib.dump(search.best_estimator_, model_file)
    print(f"\nModèle sauvegardé dans {model_file}")


if __name__ == "__main__":
    main()