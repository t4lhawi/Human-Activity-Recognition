# Dataset

### Source: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (Anguita et al., 2013), licensed CC BY 4.0.

## Collection

Thirty volunteers performed six activities while wearing a smartphone at the waist. The phone's accelerometer and gyroscope were sampled at 50 Hz. The signals were cut into fixed windows of **2.56 s (128 readings) with 50 % overlap**. Each window is one observation.

| Property | Value |
|---|---|
| Participants | 30 |
| Sampling frequency | 50 Hz |
| Window length | 2.56 s (128 readings) |
| Window overlap | 50 % |
| Features per observation | 561 |
| Train observations | 7,352 |
| Test observations | 2,947 |
| Total | 10,299 |

These values come from the official documentation and were confirmed when the files were loaded: the training set contains 21 volunteers and the test set 9 (no volunteer in common), there are no missing values and no duplicated rows, and all feature values lie in [-1, 1].

## Classes

| ID | Label | Activity | Type |
|:---:|---|---|---|
| 1 | `WALKING` | Walking | Dynamic |
| 2 | `WALKING_UPSTAIRS` | Walking upstairs | Dynamic |
| 3 | `WALKING_DOWNSTAIRS` | Walking downstairs | Dynamic |
| 4 | `SITTING` | Sitting | Static |
| 5 | `STANDING` | Standing | Static |
| 6 | `LAYING` | Laying | Static |

## Files

Rows are aligned across the `X`, `y`, and `subject` files of the same split.

| File | Content |
|---|---|
| `X_train.txt`, `X_test.txt` | Feature matrices |
| `y_train.txt`, `y_test.txt` | Activity IDs (1 to 6) |
| `subject_train.txt`, `subject_test.txt` | Volunteer ID of each observation |
| `features.txt` | Names of the 561 features |
| `activity_labels.txt` | Mapping between IDs and activity names |

## Features

The 561 features are **already extracted** from the raw signals: statistics (mean, standard deviation, min, max, and others) computed in the time and frequency domains. The classifier learns from these prepared variables, not from raw sensor streams. Although all values lie in [-1, 1], the spread differs a lot between features (standard deviations from about 0.04 to 0.75), so standardization is still applied before computing distances.

## Train/test split

The split is provided with the dataset and is kept unchanged. It is made **by volunteer** (about 70 % train, 30 % test), so test participants never appear in training. This is a harder and more realistic setting than a random split of observations, because it measures generalization to new people.
