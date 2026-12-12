# Results

Evaluation on the official test set: **2,947 observations**, volunteers unseen during training.

> The figures below are computed from the confusion matrix in [`results/confusion_matrix.png`](../results/confusion_matrix.png). They come from a run made with the earlier search grid (`K` up to 21); the grid was then extended, so **rerun training and evaluation and refresh every number on this page**. The selected hyperparameters (`K`, weights, metric) and the mean CV accuracy (grouped by volunteer) are still to be filled in from `search.best_params_` and `search.best_score_`.

## Metric definitions

For a class *c* with true positives TP, false positives FP, and false negatives FN:

- **Accuracy** = correct predictions / total predictions

  ```math
  \LARGE \text{Accuracy} = \dfrac{TP + TN}{TP + TN + FP + FN}
  ```

- **Precision**

  ```math
  \LARGE \text{Precision} = \dfrac{TP}{TP + FP}
  ```

- **Recall**

  ```math
  \LARGE \text{Recall} = \dfrac{TP}{TP + FN}
  ```

- **F1**

  ```math
  \LARGE F_1 = \dfrac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
  ```

- **Macro average** : moyenne non pondérée sur $`C`$ classes, où $`m_c`$ est la métrique de la classe $`c`$

  ```math
  \LARGE \text{Macro-}m = \dfrac{1}{C}\sum_{c=1}^{C} m_c
  ```

- **Weighted average** : moyenne pondérée par la taille des classes, où $`n_c`$ est le nombre d'échantillons réels de la classe $`c`$ et $`N = \sum_c n_c`$

  ```math
  \LARGE \text{Weighted-}m = \sum_{c=1}^{C} \dfrac{n_c}{N}\, m_c
  ```

## Overall

| Metric | Value |
|---|:---:|
| Accuracy | 0.905 (2,668 / 2,947) |
| Macro precision | 0.916 |
| Macro recall | 0.899 |
| Macro F1 | 0.901 |
| Weighted F1 | 0.904 |

## Per class

| Activity | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|:---:|
| Walking | 0.846 | 0.994 | 0.914 | 496 |
| Walking upstairs | 0.873 | 0.917 | 0.894 | 471 |
| Walking downstairs | 0.990 | 0.733 | 0.843 | 420 |
| Sitting | 0.953 | 0.788 | 0.863 | 491 |
| Standing | 0.834 | 0.976 | 0.899 | 532 |
| Laying | 0.998 | 0.985 | 0.992 | 537 |

## Confusion matrix (counts)

Rows are true activities, columns are predicted.

| True \ Predicted | Walk | Up | Down | Sit | Stand | Lay |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Walking** | 493 | 1 | 2 | 0 | 0 | 0 |
| **Upstairs** | 38 | 432 | 1 | 0 | 0 | 0 |
| **Downstairs** | 52 | 60 | 308 | 0 | 0 | 0 |
| **Sitting** | 0 | 2 | 0 | 387 | 101 | 1 |
| **Standing** | 0 | 0 | 0 | 13 | 519 | 0 |
| **Laying** | 0 | 0 | 0 | 6 | 2 | 529 |

![Confusion matrix](../results/confusion_matrix.png)

## Analysis

1. **Laying** is the easiest class (F1 0.992). Orientation relative to gravity separates it clearly from the others.
2. **Sitting vs. standing** is the main static error: 101 sitting samples (20.6 %) are labeled standing, and 13 standing samples (2.4 %) are labeled sitting.
3. **Walking downstairs** has the lowest recall (0.733). 52 samples (12.4 %) go to walking and 60 (14.3 %) to upstairs. Its precision is 0.990, so the model rarely predicts "downstairs" wrongly; it just under-predicts it.
4. **Walking** has high recall (0.994) but lower precision (0.846), because it absorbs errors from the two stair classes.
5. Errors stay **within groups**: dynamic activities are confused with each other, static ones with each other. No dynamic sample is predicted as a static posture, and the only static-to-dynamic errors are 2 sitting samples predicted as upstairs. Laying is confused with the other static classes only marginally (6 labeled sitting, 2 standing).

## Caveats

- Results depend on this dataset, its collection conditions, and its pre-computed features.
- A single test split of held-out volunteers (9 people) gives one estimate; it carries no confidence interval, and per-volunteer accuracy varies (see `results/accuracy_per_subject.png`).
