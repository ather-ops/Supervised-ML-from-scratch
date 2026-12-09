## KNN from Scratch Day-2

**Goal:** Understand and implement a complete KNN classifier from scratch using Python and NumPy.

## 1. Classification vs Regression

KNN supports two types of machine learning tasks.

| Classification | Regression |
|---|---|
| Predicts a category | Predicts a numerical value |
| Uses majority voting | Uses average of neighbors |
| Example: Spam or Ham | Example: House prices |

## 2. Distance Metrics

Distance metrics measure how close two data points are.

### A. Euclidean Distance

Measures the straight-line distance between two points.

\[
d(A,B)=\sqrt{\sum_{i=1}^{n}(A_i-B_i)^2}
\]

Example:

A = (2, 3), B = (5, 7)

\[
d=\sqrt{(5-2)^2+(7-3)^2}
\]

\[
d=\sqrt{9+16}=5
\]

### B. Manhattan Distance

Measures distance by adding the absolute differences between corresponding coordinates.

\[
d(A,B)=\sum_{i=1}^{n}|A_i-B_i|
\]

Example:

A = (2, 3), B = (5, 7)

\[
d=|5-2|+|7-3|
\]

\[
d=3+4=7
\]

**Difference:**
- Euclidean: Straight-line distance.
- Manhattan: Sum of distances along coordinate directions.

## 3. Choosing the Value of K

K represents the number of nearest neighbors considered during prediction.

Example:

- K = 1: Uses the closest neighbor.
- K = 3: Uses the three closest neighbors.
- K = 5: Uses the five closest neighbors.

### Effect of K

**Small K:**
- Sensitive to individual data points and noise.
- Can produce complex decision boundaries.
- May overfit.

**Large K:**
- Considers more neighboring points.
- Produces smoother decision boundaries.
- May underfit if K becomes too large.

The best K depends on the dataset. We can experiment with different values and select one using validation or cross-validation.

Odd values can reduce voting ties in binary classification, but don't guarantee that ties cannot occur.

## 4. Majority Voting

KNN classification predicts the class that appears most frequently among the K nearest neighbors.

Example:

K = 5

Nearest neighbor labels:

Apple, Orange, Apple, Apple, Orange

| Class | Votes |
|---|---:|
| Apple | 3 |
| Orange | 2 |

**Prediction = Apple**

If multiple classes receive the same highest number of votes, we need a defined tie-breaking strategy.

## 5. Feature Scaling

Feature scaling transforms numerical features to comparable scales.

Why is it important?

Imagine a dataset with:

- Age: 18–60
- Salary: 20,000–200,000

Salary has a much larger numerical range. It can dominate distance calculations even when age is also important.

### A. Min-Max Scaling

Transforms values into a specified range, commonly 0 to 1.

\[
X'=\frac{X-X_{\min}}{X_{\max}-X_{\min}}
\]

### B. Standardization

Transforms values based on their mean and standard deviation.

\[
X'=\frac{X-\mu}{\sigma}
\]

Where:
- \(X\) = Original value
- \(\mu\) = Mean
- \(\sigma\) = Standard deviation

**Important:** Calculate scaling parameters using training data only, then apply those same parameters to test data. This prevents data leakage.

## 6. KNN Algorithm Workflow

1. Receive training features and labels.
2. Store the training dataset.
3. Receive a new data point.
4. Calculate its distance from every training point.
5. Sort the distances.
6. Select the K nearest neighbors.
7. Collect their labels.
8. Apply majority voting.
9. Return the predicted class.

## 7. KNN Implementation Architecture

We will build our own reusable classifier.

```python
class KNNClassifier:

    def __init__(self, k=3):
        pass

    def fit(self, X, y):
        pass

    def euclidean_distance(self, x1, x2):
        pass

    def manhattan_distance(self, x1, x2):
        pass

    def predict_single(self, x):
        pass

    def predict(self, X):
        pass
```

### Responsibilities

| Method | Responsibility |
|---|---|
| `__init__()` | Initialize K and configuration |
| `fit()` | Store training data |
| `euclidean_distance()` | Calculate Euclidean distance |
| `manhattan_distance()` | Calculate Manhattan distance |
| `predict_single()` | Find neighbors and predict one sample |
| `predict()` | Predict multiple samples |

## 8. Model Evaluation

After implementation, we will evaluate our classifier.

### Accuracy

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

### Precision

\[
Precision=\frac{TP}{TP+FP}
\]

### Recall

\[
Recall=\frac{TP}{TP+FN}
\]

### F1-score

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

We will also examine the confusion matrix to understand correct and incorrect predictions.

## 9. Time and Space Complexity

Let:
- \(n\) = Number of training samples
- \(d\) = Number of features

| Operation | Complexity |
|---|---|
| Storing training data | \(O(1)\) additional reference storage |
| Training data storage | \(O(nd)\) |
| Distance calculation for one sample | \(O(d)\) |
| Distances for all training samples | \(O(nd)\) |
| Full sorting of distances | \(O(n\log n)\) |
| One prediction with full sorting | \(O(nd+n\log n)\) |

KNN has relatively little training computation but can be expensive during prediction.

## 10. Advantages and Limitations

### Advantages
- Simple to understand and implement.
- No complex training process.
- Supports classification and regression.
- Can model nonlinear decision boundaries.

### Limitations
- Prediction can be slow on large datasets.
- Sensitive to feature scaling.
- Sensitive to irrelevant features and noise.
- Choosing K can affect performance significantly.
- Requires storing training data.
