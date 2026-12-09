# K-Nearest Neighbors (KNN) — Day 1

**Goal:** Understand the working principle of KNN and implement Euclidean distance using NumPy.

## KNN

K-Nearest Neighbors (KNN) is a **supervised machine learning algorithm** used for classification and regression.

It predicts the output of a new data point by examining the K closest data points in the training dataset.

### Example

Suppose we have a dataset containing Apple and Orange information.

A new fruit arrives. KNN:
1. Calculates its distance from existing fruits.
2. Finds the K nearest fruits.
3. Checks their labels.
4. Predicts based on the majority class.

If K = 3 and the nearest neighbors are:

- Apple
- Apple
- Orange

**Prediction = Apple**, because Apple receives the majority vote.

## How KNN Works

KNN follows four main steps:

1. Store the training dataset.
2. Calculate distances between the new point and training points.
3. Select the K nearest neighbors.
4. Use majority voting to predict the class.

### KNN also called a Lazy Learning Algorithm?

KNN does not learn model weights or build an explicit mathematical model during training.

Instead, it stores the training data and performs calculations when a new prediction is requested.

This is why KNN is called a **lazy learner**.

## Euclidean Distance

Euclidean distance measures the straight-line distance between two points.

For two points:

A = (x₁, y₁)

B = (x₂, y₂)

The formula is:

d(A,B) = np.sqrt(x2-x1)**2 + (y2-y1)**2

## Key points

- KNN is a supervised learning algorithm.
- It can perform classification and regression.
- K represents the number of nearest neighbors.
- Distance determines which points are considered nearest.
- Classification uses majority voting.
- KNN is a lazy learning algorithm.
- Euclidean distance measures straight-line distance.


**Completed:** KNN fundamentals and Euclidean distance implementation.
