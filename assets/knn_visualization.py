"""
Visualise comment le KNN classe un échantillon de test du jeu de données UCI HAR.

Les caractéristiques sont standardisées, puis projetées en 2D par ACP (PCA)
uniquement pour l'affichage. Les voisins sont calculés dans l'espace complet
standardisé à 561 dimensions (comme le fait le vrai modèle) ; ils peuvent donc
paraître un peu dispersés dans la projection 2D.

Utilisation (depuis la racine du projet) :
    python src/visualize_knn.py
    python src/visualize_knn.py --index 42 --max-k 15

Sorties :
    assets/knn_visualization.gif   animation, K = 1 .. max-k
    assets/knn_visualization.png   image fixe pour le K choisi
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
OUT = ROOT / "assets"

ACTIVITIES = {
    1: "Walking",
    2: "Walking upstairs",
    3: "Walking downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}
COLORS = {k: plt.cm.tab10(i) for i, k in enumerate(ACTIVITIES)}


def load_split(split):
    """Charge les caractéristiques et les étiquettes d'un sous-ensemble (train/test)."""
    X = pd.read_csv(DATA / split / f"X_{split}.txt", sep=r"\s+", header=None).values
    y = pd.read_csv(DATA / split / f"y_{split}.txt", header=None).values.ravel()
    return X, y


def draw(ax, k, ctx):
    """Dessine une image : les K plus proches voisins de l'échantillon de test."""
    ax.clear()
    Ztr, ytr = ctx["Ztr"], ctx["ytr"]
    q, true_label = ctx["q"], ctx["true_label"]
    nbr = ctx["idx"][:k]

    for label, name in ACTIVITIES.items():
        m = ytr == label
        ax.scatter(Ztr[m, 0], Ztr[m, 1], s=6, alpha=0.25,
                   color=COLORS[label], label=name)

    for i in nbr:
        ax.plot([q[0], Ztr[i, 0]], [q[1], Ztr[i, 1]],
                color="black", lw=0.7, alpha=0.6)
    ax.scatter(Ztr[nbr, 0], Ztr[nbr, 1], s=60, facecolors="none",
               edgecolors="black", linewidths=1.2, zorder=3)
    ax.scatter(*q, marker="*", s=350, color="gold",
               edgecolors="black", linewidths=1.2, zorder=4,
               label="Échantillon de test")

    votes = Counter(ytr[nbr])
    pred = votes.most_common(1)[0][0]
    ok = "correcte" if pred == true_label else "erronée"
    ax.set_title(
        f"K = {k}  |  prédiction : {ACTIVITIES[pred]} ({ok})\n"
        f"activité réelle : {ACTIVITIES[true_label]}",
        fontsize=12,
    )
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    handles = [
    Line2D([0], [0], marker="o", linestyle="", markersize=8,
           markerfacecolor=COLORS[label], markeredgecolor="none",
           label=name)
    for label, name in ACTIVITIES.items()
    ]
    handles.append(
        Line2D([0], [0], marker="*", linestyle="", markersize=14,
            markerfacecolor="gold", markeredgecolor="black",
            label="Échantillon de test")
    )
    ax.legend(handles=handles, loc="upper right", fontsize=10, framealpha=0.9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0,
                   help="indice de l'échantillon de test")
    p.add_argument("--max-k", type=int, default=15)
    p.add_argument("--static-k", type=int, default=5, help="K pour l'image PNG")
    p.add_argument("--fps", type=int, default=2)
    args = p.parse_args()

    Xtr, ytr = load_split("train")
    Xte, yte = load_split("test")

    # Standardisation (ajustée sur l'entraînement uniquement)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    # Projection 2D pour l'affichage
    pca = PCA(n_components=2, random_state=42).fit(Xtr_s)
    Ztr = pca.transform(Xtr_s)
    q = pca.transform(Xte_s[[args.index]])[0]

    # Voisins calculés dans l'espace complet standardisé
    nn = NearestNeighbors(n_neighbors=args.max_k).fit(Xtr_s)
    _, idx = nn.kneighbors(Xte_s[[args.index]])

    ctx = dict(Ztr=Ztr, ytr=ytr, q=q, idx=idx[0], true_label=yte[args.index])

    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))

    draw(ax, args.static_k, ctx)
    fig.tight_layout()
    fig.savefig(OUT / "knn_visualization.png", dpi=150)

    anim = FuncAnimation(fig, lambda k: draw(ax, k, ctx),
                         frames=range(1, args.max_k + 1), interval=500)
    anim.save(OUT / "knn_visualization.gif", writer=PillowWriter(fps=args.fps), dpi=100)
    plt.close(fig)
    print(f"Fichiers enregistrés dans {OUT}/")


if __name__ == "__main__":
    main()