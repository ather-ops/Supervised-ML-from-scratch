import numpy as np

# Euclidean distance
def euclidean_distance(point1,point2):
    """
    Calculates the euclidean distance between two points
    """
    diff = point1 - point2
    squared = diff**2
    total = np.sum(squared)
    return np.sqrt(total)

# Manhattan Distance
def manhattan_distance(point1,point2):
    """
    Calculates the manhttan disatnce between two points
    """
    diff = np.abs(point1-point2)
    return np.sum(diff)
