import numpy as np
from src.distance import euclidean_distance,manhattan_distance

class KNNClassifier:
    def __init__(self,k = 3, metrix = "euclidean"):
        self.k = k
        self.metrix = metrix
        self.X_train = None
        self.y_train = None

    def fit(self,X,y):
        X = np.asarray(X)
        y = np.asarray(y)

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        if self.k <= 0 or self.k > len(X):
            raise ValueError("K must be between 1 and the number of samples")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        self.X_train = X
        self.y_train = y

# Testing
model = KNNClassifier(k = 3)
model.fit(
    [[2,3],[5,7],[1,4]],
    ["A","B","A"]
)

print(model.X_train)
print(model.y_train)
