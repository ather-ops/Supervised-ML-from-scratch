import numpy as np
from src.distance import euclidean_distance , manhattan_distance

point1 = np.array([2,3])
point2 = np.array([5,7])

print("Euclidean distance:",euclidean_distance(point1,point2))
print("Manhattan distance:",manhattan_distance(point1,point2))
