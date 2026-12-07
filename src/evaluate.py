"""Évaluation du modèle KNN sur l'ensemble de test.

Charge models/best_knn_model.joblib (pipeline StandardScaler + KNN), prédit
sur les données de test BRUTES, puis calcule l'accuracy, le rapport de
classification, la matrice de confusion, les erreurs les plus fréquentes et
l'accuracy par participant. Les résultats sont sauvegardés dans results/.
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # pas d'affichage nécessaire : on sauvegarde les figures
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocessing import ACTIVITY_LABELS, MODELS_PATH, PROJECT_ROOT, load_split

RESULTS_PATH = PROJECT_ROOT / "results"

LABEL_IDS = list(ACTIVITY_LABELS.keys())
TARGET_NAMES = list(ACTIVITY_LABELS.values())


def plot_confusion_matrices(y_true, y_pred, output_file):
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    cm_norm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES, ax=axes[0])
    axes[0].set_title("Matrice de confusion (effectifs)")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=TARGET_NAMES, yticklabels=TARGET_NAMES,
                vmin=0, vmax=1, ax=axes[1])
    axes[1].set_title("Matrice de confusion (proportions par classe réelle)")

    for ax in axes:
        ax.set_xlabel("Activité prédite")
        ax.set_ylabel("Activité réelle")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")

    plt.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm


def top_errors(cm, n=5) -> pd.DataFrame:
    """Paires (activité réelle, activité prédite) les plus confondues."""
    errors = [
        (ACTIVITY_LABELS[t], ACTIVITY_LABELS[p], int(cm[i, j]))
        for i, t in enumerate(LABEL_IDS)
        for j, p in enumerate(LABEL_IDS)
        if i != j and cm[i, j] > 0
    ]
    df = pd.DataFrame(
        errors,
        columns=["Activité réelle", "Activité prédite", "Nombre d'erreurs"],
    )
    return df.sort_values("Nombre d'erreurs", ascending=False).head(n)


def plot_subject_accuracy(y_true, y_pred, subjects, overall_acc, output_file):
    results = pd.DataFrame({
        "subject": subjects.to_numpy(),
        "correct": y_true.to_numpy() == y_pred,
    })
    acc = results.groupby("subject")["correct"].mean()

    plt.figure(figsize=(10, 5))
    acc.plot(kind="bar")
    plt.axhline(overall_acc, color="red", linestyle="--", label="Accuracy globale")
    plt.title("Accuracy par participant — Ensemble de test")
    plt.xlabel("Identifiant du participant")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    return acc


def main():
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    # Le pipeline contient déjà le scaler : on lui donne X_test brut.
    X_test, y_test, subject_test = load_split("test")
    model = joblib.load(MODELS_PATH / "best_knn_model.joblib")
    print("Modèle chargé :", model)
    print("Dimensions de X_test :", X_test.shape)

    y_pred = model.predict(X_test)

    # Accuracy globale
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy sur l'ensemble de test : "
          f"{test_accuracy:.4f} ({test_accuracy * 100:.2f} %)")

    # Rapport de classification
    report = classification_report(y_test, y_pred, labels=LABEL_IDS, target_names=TARGET_NAMES, digits=3)
    print("\n" + report)

    # Matrice de confusion
    cm = plot_confusion_matrices(y_test, y_pred, RESULTS_PATH / "confusion_matrix.png")
    print(f"Figure sauvegardée dans {RESULTS_PATH / 'confusion_matrix.png'}")

    # Erreurs les plus fréquentes
    n_errors = int((y_test.to_numpy() != y_pred).sum())
    print(f"\nNombre total d'erreurs : {n_errors} sur {len(y_test)}")
    print(top_errors(cm).to_string(index=False))

    # Accuracy par participant
    subject_acc = plot_subject_accuracy(
        y_test, y_pred, subject_test, test_accuracy,
        RESULTS_PATH / "accuracy_per_subject.png",
    )
    print("\nAccuracy par participant :")
    print(subject_acc.round(3).to_string())

    # Rapport texte
    report_file = RESULTS_PATH / "classification_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("Évaluation du modèle KNN — ensemble de test\n")
        f.write(f"Accuracy globale : {test_accuracy:.4f}\n\n")
        f.write(report)
    print(f"\nRapport sauvegardé dans {report_file}")


if __name__ == "__main__":
    main()