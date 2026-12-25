<h4 align="center">

[English](README.md) | [Français](README.fr.md)

</h4>

---

<div align="center">

# Reconnaissance d’activités humaines avec les K plus proches voisins

**Classification de six activités physiques à partir des capteurs inertiels d’un smartphone**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Exactitude test](https://img.shields.io/badge/Exactitude%20test-90%2C5%25-2ea44f)
![Licence du jeu de données](https://img.shields.io/badge/Donn%C3%A9es-CC%20BY%204.0-lightgrey)

</div>

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/20808db8-1705-4715-9668-7f7cd2ef1ef2"
       width="1000" alt="Reconnaissance d’activités humaines avec KNN" />
</div>

---

## Table des matières

- **[Présentation](#présentation)**
- **[Résultats clés](#résultats-clés)**
- **[Objectifs](#objectifs)**
- **[Jeu de données](#jeu-de-données)**
- **[Méthodologie](#méthodologie)**
- **[Visualisation de KNN](#visualisation-de-knn)**
- **[Structure du projet](#structure-du-projet)**
- **[Prise en main](#prise-en-main)**
- **[Utilisation](#utilisation)**
- **[Résultats détaillés](#résultats-détaillés)**
- **[Limites et perspectives](#limites-et-perspectives)**
- **[Documentation](#documentation)**
- **[Technologies](#technologies)**
- **[Cadre académique](#cadre-académique)**
- **[Auteurs](#auteurs)**
- **[Références](#références)**
- **[Licence](#licence)**

---

## Présentation

La reconnaissance d’activités humaines (HAR, *Human Activity Recognition*) consiste à identifier l’activité physique d’une personne à partir de données issues de capteurs portés ou mobiles. Elle est utilisée dans le suivi médical, le suivi sportif et l’informatique sensible au contexte.

Ce projet met en œuvre un classifieur supervisé qui reconnaît six activités quotidiennes à partir des signaux de l’accéléromètre et du gyroscope d’un smartphone. Il s’appuie sur l’algorithme des **K plus proches voisins (KNN)** et sur le jeu de données **UCI Human Activity Recognition Using Smartphones**, et couvre toute la démarche : exploration des données, prétraitement, mise à l’échelle des variables, réglage des hyperparamètres et évaluation.

## Résultats clés

| Métrique (ensemble de test, 2 947 échantillons) | Valeur |
|---|:---:|
| Exactitude (*accuracy*) | **90,5 %** |
| Score F1 macro | 0,901 |
| Activité la mieux reconnue | Allongé (F1 = 0,992) |
| Activité la plus difficile | Descente d’escaliers (rappel = 0,733) |

Le modèle reconnaît très bien les postures et la marche à plat. La plupart des erreurs concernent la distinction entre **assis et debout** et entre les **trois activités de marche**. Voir les [résultats détaillés](#résultats-détaillés).

## Objectifs

- Comprendre les bases de l’apprentissage automatique supervisé.
- Explorer et analyser le jeu de données UCI HAR.
- Prétraiter les données et mettre les variables à l’échelle.
- Implémenter un classifieur KNN.
- Optimiser les hyperparamètres, en particulier le nombre de voisins (`K`).
- Évaluer le modèle avec des métriques de classification adaptées.
- Interpréter et discuter les résultats expérimentaux.

## Jeu de données

**[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)**

| Propriété | Valeur |
|---|---|
| Participants | 30 volontaires (smartphone porté à la taille) |
| Capteurs | Accéléromètre et gyroscope |
| Fréquence d’échantillonnage | 50 Hz |
| Fenêtres de signal | 2,56 s (128 mesures), recouvrement de 50 % |
| Variables | 561 (statistiques temporelles et fréquentielles pré-extraites) |
| Observations | 10 299 (7 352 en apprentissage / 2 947 en test) |
| Classes d’activités | 6 |

### Classes d’activités

| Étiquette | Activité | Activité (anglais) | Nature |
|:---:|---|---|---|
| 1 | Marche | Walking | Dynamique |
| 2 | Montée d’escaliers | Walking upstairs | Dynamique |
| 3 | Descente d’escaliers | Walking downstairs | Dynamique |
| 4 | Assis | Sitting | Statique |
| 5 | Debout | Standing | Statique |
| 6 | Allongé | Laying | Statique |

> **Remarque :** le jeu de données est fourni avec une séparation apprentissage/test prédéfinie, faite **par volontaire** : les participants du test n’apparaissent jamais dans l’ensemble d’apprentissage. Cette séparation est conservée pendant tout le développement et l’évaluation. Les résultats sont ainsi comparables aux travaux publiés et mesurent la généralisation à de *nouvelles personnes*. Plus de détails dans [`docs/DATASET.md`](docs/DATASET.md).

## Méthodologie

| Étape | Phase | Description |
|:---:|---|---|
| 1 | Compréhension des données | Examiner la structure du jeu de données, les variables, les étiquettes et les classes d’activités. |
| 2 | Analyse exploratoire | Analyser la distribution des variables et la fréquence des classes. |
| 3 | Prétraitement | Charger les ensembles prédéfinis, vérifier les dimensions, les valeurs manquantes et les doublons. |
| 4 | Mise à l’échelle | Standardiser les variables (`StandardScaler`) pour que chacune contribue de façon équilibrée au calcul des distances. |
| 5 | Développement du modèle | Implémenter un KNN de référence (`K=5`, pondération uniforme, distance euclidienne). |
| 6 | Optimisation des hyperparamètres | `GridSearchCV` avec validation croisée à 5 plis **groupée par volontaire** (`GroupKFold`) sur 44 configurations (220 entraînements). |
| 7 | Évaluation | Mesurer l’exactitude, la précision, le rappel, le score F1 et établir la matrice de confusion. |
| 8 | Discussion | Interpréter les résultats et identifier des pistes d’amélioration. |

La standardisation et le classifieur sont enchaînés dans un même `Pipeline` scikit-learn : le `StandardScaler` est donc ajusté uniquement sur la partie d’apprentissage de chaque pli. Les plis sont construits avec `GroupKFold` sur l’identifiant du volontaire, de sorte que les plis de validation ne contiennent que des volontaires absents de l’apprentissage, comme pour l’ensemble de test. Celui-ci n’influence jamais la mise à l’échelle ni la sélection du modèle (**aucune fuite de données**).

Espace de recherche :

| Paramètre | Valeurs |
|---|---|
| `n_neighbors` | 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71 |
| `weights` | `uniform`, `distance` |
| `metric` | `euclidean`, `manhattan` |

Tous les détails se trouvent dans [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Visualisation de KNN

KNN classe un nouvel échantillon en cherchant ses `K` plus proches voisins dans l’ensemble d’apprentissage, puis en retenant l’étiquette majoritaire. L’animation ci-dessous montre les voisins d’un échantillon de test lorsque `K` augmente (projection par ACP, uniquement pour l’affichage).

<div align="center">
  <img src="assets/knn_visualization.gif" width="700" alt="Visualisation de l’algorithme KNN" />
</div>

## Structure du projet

```text
Human-Activity-Recognition/
├── assets/
│   └── knn_visualization.gif
│
├── dataset/
│   ├── train/
│   ├── test/
│   └── processed/
│
├── docs/
│   ├── DATASET.md
│   ├── METHODOLOGY.md
│   └── RESULTS.md
│
├── reports/
│   ├── HAR_KNN_report.pdf
│   └── HAR_KNN_presentation.pdf
|
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_knn_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── models/
│   ├── knn_model.joblib
│   └── scaler.joblib
│
├── results/
│   ├── accuracy_per_subject.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── .gitignore
│
├── README.md       ← English
├── README.fr.md    ← French
│
└── requirements.txt
```

| Chemin | Description |
|---|---|
| `assets/` | Images et animations utilisées dans la documentation. |
| `dataset/` | Données UCI HAR avec la séparation `train/` et `test/` d’origine. `processed/` contient les tableaux standardisés générés par `preprocessing.py` (non suivis par Git). |
| `docs/` | Documentation détaillée : données, méthodologie, résultats. |
| `notebooks/` | Notebooks numérotés : exploration, prétraitement, entraînement et évaluation. |
| `models/` | `knn_model.joblib` : pipeline entraîné (standardisation + KNN). `scaler.joblib` : `StandardScaler` seul. Les deux sont enregistrés avec Joblib. |
| `results/` | Sorties de l’évaluation : matrice de confusion et rapport de classification. |
| `src/` | Scripts réutilisables de prétraitement, d’entraînement et d’évaluation. |
| `requirements.txt` | Dépendances Python. |
| `.gitignore` | Fichiers et dossiers exclus du suivi de version. |

## Prise en main

Choisissez la façon dont vous souhaitez exécuter le projet.

### Option A : Google Colab (sans installation)

Rien à installer : un compte Google suffit. Cliquez sur un badge, puis sur **Exécution → Tout exécuter**.

| Notebook | Ouvrir |
|---|---|
| **01 Exploration des données** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/01_data_exploration.ipynb) |
| **02 Prétraitement des données** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/02_data_preprocessing.ipynb) |
| **03 Entraînement du modèle KNN** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/03_knn_model_training.ipynb) |
| **04 Évaluation du modèle** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t4lhawi/Human-Activity-Recognition/blob/main/notebooks/04_model_evaluation.ipynb) |

La première cellule de chaque notebook clone le dépôt et télécharge automatiquement le jeu de données. Exécutez les notebooks dans l'ordre, au sein de la même session.

### Option B : Exécution en local

#### Prérequis

- Python 3.9 ou version ultérieure
- `pip` (ou `conda`)

#### Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/t4lhawi/Human-Activity-Recognition.git
cd Human-Activity-Recognition

# 2. (Recommandé) Créer et activer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Sous Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

#### Mise en place du jeu de données

Téléchargez le jeu de données depuis le [dépôt UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) et extrayez-le dans `dataset/`, en conservant intacts les dossiers d'origine `train/` et `test/`.

## Utilisation

> Sur Google Colab, ouvrez simplement les notebooks (Option A ci-dessus). Cette section concerne l'exécution en local.

### Notebooks (recommandé)

Lancez Jupyter et exécutez les notebooks dans l'ordre :

```bash
jupyter notebook
```

1. `01_data_exploration.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_knn_model_training.ipynb`
4. `04_model_evaluation.ipynb`

### Scripts

```bash
python src/preprocessing.py   # vérifier les données, sauvegarder les tableaux standardisés + le scaler (optionnel : non requis par les deux scripts suivants)
python src/train.py           # validation croisée groupée, recherche par grille, sauvegarde du pipeline
python src/evaluate.py        # métriques sur le test + matrice de confusion
```

## Résultats détaillés

Évaluation sur l’ensemble de test officiel (2 947 observations de volontaires absents de l’apprentissage).

<div align="center">
  <img src="results/confusion_matrix.png" width="900" alt="Matrice de confusion du modèle KNN sur l’ensemble de test" />
</div>

### Métriques globales

| Métrique | Valeur |
|---|:---:|
| Exactitude | 0,905 |
| Précision macro | 0,916 |
| Rappel macro | 0,899 |
| Score F1 macro | 0,901 |
| Score F1 pondéré | 0,904 |

### Métriques par classe

| Activité | Précision | Rappel | Score F1 | Effectif |
|---|:---:|:---:|:---:|:---:|
| Marche | 0,846 | 0,994 | 0,914 | 496 |
| Montée d’escaliers | 0,873 | 0,917 | 0,894 | 471 |
| Descente d’escaliers | 0,990 | 0,733 | 0,843 | 420 |
| Assis | 0,953 | 0,788 | 0,863 | 491 |
| Debout | 0,834 | 0,976 | 0,899 | 532 |
| Allongé | 0,998 | 0,985 | 0,992 | 537 |

### Hyperparamètres retenus

| Paramètre | Valeur |
|---|:---:|
| Meilleur `K` | _21_ |
| Pondération | _uniform_ |
| Distance | _manhattan_ |
| Exactitude moyenne en validation croisée | _0,895_ |

> Valeurs issues de `search.best_params_` et `search.best_score_` (`GroupKFold` à 5 plis par volontaire).

### Interprétation

- La position **allongée** est reconnue presque parfaitement (F1 = 0,992) : l’orientation du téléphone par rapport à la gravité est très caractéristique.
- La confusion **assis ↔ debout** est la principale erreur entre activités statiques : 101 des 491 échantillons « assis » (20,6 %) sont prédits « debout ». Les deux postures produisent très peu de mouvement et une orientation similaire.
- La **descente d’escaliers** a le rappel le plus faible (0,733) : 12,4 % des échantillons sont prédits « marche » et 14,3 % « montée d’escaliers ». La précision est élevée (0,990) : quand le modèle prédit une descente, il a presque toujours raison, mais il en manque beaucoup.
- Les **activités dynamiques** sont surtout confondues entre elles, jamais avec les postures statiques.

Détails complémentaires dans [`docs/RESULTS.md`](docs/RESULTS.md).

## Limites et perspectives

- **Peu de volontaires.** La validation croisée est groupée par volontaire (`GroupKFold`), ce qui évite la fuite entre sujets que provoqueraient les fenêtres qui se recouvrent. Mais avec seulement 21 volontaires d’apprentissage, chaque pli en contient 4 ou 5 et les scores varient sensiblement d’un pli à l’autre : les petits écarts entre configurations ne sont pas significatifs.
- **Plage de recherche.** Une recherche par grille ne trouve la meilleure valeur que dans la plage fournie. Le code affiche un avertissement si le `K` retenu se trouve au bord de la grille.
- Comparer KNN aux arbres de décision, aux forêts aléatoires et aux SVM.
- Étudier la sélection de variables ou la réduction de dimension (ACP, par exemple), qui accélérerait aussi la prédiction avec KNN.
- Analyser plus finement les échantillons mal classés, en particulier la descente d’escaliers et la paire assis/debout.
- Tester le modèle sur de nouveaux enregistrements de smartphone, en respectant le format de variables attendu.
- Envisager un modèle léger pour un déploiement embarqué.

Les résultats dépendent du jeu de données, de son mode de collecte et des variables fournies ; ils ne garantissent pas des performances identiques dans toutes les situations réelles.

## Documentation

| Document | Contenu |
|---|---|
| [`docs/DATASET.md`](docs/DATASET.md) | Description des données, fichiers, séparation et types de variables |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Pipeline, prévention des fuites, validation croisée, hyperparamètres |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Définition des métriques, résultats complets, analyse des confusions |

## Technologies

| Outil | Rôle |
|---|---|
| **[Python](https://www.python.org/)** | Langage principal |
| **[Jupyter Notebook](https://jupyter.org/)** | Expérimentation et analyse interactives |
| **[NumPy](https://numpy.org/)** | Calcul numérique |
| **[Pandas](https://pandas.pydata.org/)** | Manipulation et analyse des données |
| **[Matplotlib](https://matplotlib.org/)** | Visualisation des données |
| **[Seaborn](https://seaborn.pydata.org/)** | Visualisation statistique |
| **[Scikit-learn](https://scikit-learn.org/)** | Implémentation et évaluation du modèle |
| **[Joblib](https://joblib.readthedocs.io/)** | Sauvegarde du modèle |

## Cadre académique

Ce projet a été réalisé dans le cadre de la filière Génie des Systèmes Électroniques, Informatique et Réseaux: Systèmes Embarqués, module *Python avancé*, année universitaire 2026–2027.

| | |
|---|---|
| **Établissement** | [École Nationale des Sciences Appliquées d’Oujda (ENSAO)](https://ensao.ump.ma/fr) |
| **Université** | [Université Mohammed Premier (UMP)](https://www.ump.ma/) |
| **Filière** | Génie des Systèmes Électroniques, Informatique et Réseaux: Systèmes Embarqués |
| **Encadrant** | M. [Mohamed Emharref](https://www.linkedin.com/in/mohamed-emharraf-45998823/) |

## Auteurs

- **Mohamed Talhaoui** : [@t4lhawi](https://github.com/t4lhawi)
- **Mohamed Hrir** : [@HrirMohamed](https://github.com/HrirMohamed)

## Références

- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

## Licence

Le jeu de données est distribué sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Consultez le [dépôt UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) d’origine pour les conditions complètes de licence et d’attribution.