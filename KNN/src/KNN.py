import numpy as np
from src.distance import euclidean_distance,manhattan_distance
from src.evalution import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score

class KNNClassifier:
    def __init__(self,k = 3, metric = "euclidean"):
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None

    def fit(self,X,y):
        X = np.asarray(X)
        y = np.asarray(y)

        if len(X) != len(y):
            raise ValueError("X and y mustb have the same number of samples")
        if self.k <= 0 or self.k > len(X):
            raise ValueError("K must be between 1 and the number of samples")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        self.X_train = X
        self.y_train = y
    def predict_single(self,x):
        if self.X_train is None:
            raise ValueError("Model must be fitted before prediction")
        if self.metric == "euclidean":
            distances = []
            for val in self.X_train:
                dis = euclidean_distance(x,val)
                distances.append(dis)
        elif self.metric == "manhattan":
            distances = []
            for val in self.X_train:
                dis  = manhattan_distance(x,val)
                distances.append(dis)
        else:
            raise ValueError("Unsupported distance metrix")

        nearest_indices = np.argsort(distances)[:self.k]
        nearest_labels = self.y_train[nearest_indices]

        labels,count = np.unique(nearest_labels,return_counts=True)
        best_index = np.argmax(count)
        prediction = labels[best_index]
        return prediction
    def predict(self,X):
        predictions  = []
        for x in X:
            pred = self.predict_single(x)
            predictions.append(pred)
        return np.array(predictions)
    def evaluate(self, y_true, y_pred, positive_label):
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        precision = precision_score(y_true, y_pred, positive_label)
        recall = recall_score(y_true, y_pred, positive_label)
        f1 = f1_score(y_true, y_pred, positive_label)

        return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
        }

# Testing
X = np.array([
    [2, 3],
    [3, 4],
    [8, 9],
    [9, 8]
])

y = np.array(["A", "A", "B", "B"])

model = KNNClassifier(k=3, metric="euclidean")
model.fit(X, y)

# Test Data
test_samples = np.array([
    [3, 3],
    [8, 8],
    [2, 4]
])
y_test = np.array(["A", "B", "A"])

predictions = model.predict(test_samples)

results = model.evaluate(y_test, predictions, positive_label="A")

for metric, value in results.items():
    print(f"{metric}:")
    print(value)
