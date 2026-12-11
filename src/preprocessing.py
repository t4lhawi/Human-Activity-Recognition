"""Prétraitement des données — Reconnaissance d'activités humaines avec KNN.

Charge le jeu de données brut, vérifie sa cohérence, standardise les
caractéristiques (le scaler est ajusté uniquement sur train) et sauvegarde
les tableaux préparés ainsi que le scaler.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset"
PROCESSED_PATH = DATASET_PATH / "processed"
MODELS_PATH = PROJECT_ROOT / "models"

ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


def load_split(split: str, dataset_path: Path = DATASET_PATH):
    """Charge X, y et subject pour `split` ('train' ou 'test').

    Retourne (X: DataFrame, y: Series, subject: Series).
    """
    folder = dataset_path / split
    X = pd.read_csv(folder / f"X_{split}.txt", sep=r"\s+", header=None)
    y = pd.read_csv(folder / f"y_{split}.txt", header=None).squeeze("columns")
    subject = pd.read_csv(
        folder / f"subject_{split}.txt", header=None
    ).squeeze("columns")
    y.name = "activity"
    subject.name = "subject"
    return X, y, subject


def check_consistency(X_train, y_train, subject_train, X_test, y_test, subject_test):
    """Vérifie les dimensions et affiche quelques contrôles de qualité."""
    assert len(X_train) == len(y_train) == len(subject_train), \
        "Les dimensions de train ne correspondent pas."
    assert len(X_test) == len(y_test) == len(subject_test), \
        "Les dimensions de test ne correspondent pas."
    assert X_train.shape[1] == X_test.shape[1], \
        "Le nombre de caractéristiques diffère entre train et test."

    print("Valeurs manquantes dans X_train :", X_train.isnull().sum().sum())
    print("Valeurs manquantes dans X_test  :", X_test.isnull().sum().sum())
    print("Lignes dupliquées dans X_train  :", X_train.duplicated().sum())
    print("Lignes dupliquées dans X_test   :", X_test.duplicated().sum())
    print("Labels présents dans train      :", sorted(y_train.unique().tolist()))
    print("Labels présents dans test       :", sorted(y_test.unique().tolist()))
    print("Volontaires communs train/test  :",
          set(subject_train) & set(subject_test))


def standardize(X_train, X_test):
    """Ajuste le scaler sur train uniquement, puis transforme train et test."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return scaler, X_train_scaled, X_test_scaled


def save_outputs(scaler, X_train_scaled, X_test_scaled,
                 y_train, y_test, subject_train, subject_test):
    """Sauvegarde les tableaux préparés et le scaler."""
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    np.save(PROCESSED_PATH / "X_train_scaled.npy", X_train_scaled)
    np.save(PROCESSED_PATH / "X_test_scaled.npy", X_test_scaled)
    np.save(PROCESSED_PATH / "y_train.npy", y_train.to_numpy())
    np.save(PROCESSED_PATH / "y_test.npy", y_test.to_numpy())
    np.save(PROCESSED_PATH / "subject_train.npy", subject_train.to_numpy())
    np.save(PROCESSED_PATH / "subject_test.npy", subject_test.to_numpy())
    joblib.dump(scaler, MODELS_PATH / "scaler.joblib")

    print(f"Données prétraitées sauvegardées dans {PROCESSED_PATH}")
    print(f"Scaler sauvegardé dans {MODELS_PATH / 'scaler.joblib'}")


def main():
    X_train, y_train, subject_train = load_split("train")
    X_test, y_test, subject_test = load_split("test")

    print("Dimensions de X_train :", X_train.shape)
    print("Dimensions de X_test  :", X_test.shape)

    check_consistency(X_train, y_train, subject_train, X_test, y_test, subject_test)

    scaler, X_train_scaled, X_test_scaled = standardize(X_train, X_test)

    print("\nMoyenne (5 premières caractéristiques, train) :",
          X_train_scaled.mean(axis=0)[:5])
    print("Écart-type (5 premières caractéristiques, train) :",
          X_train_scaled.std(axis=0)[:5])

    save_outputs(scaler, X_train_scaled, X_test_scaled, y_train, y_test, subject_train, subject_test)


if __name__ == "__main__":
    main()