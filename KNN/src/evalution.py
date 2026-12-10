import numpy as np

def accuarcy_score(y_true,y_pred):
    y_ture = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_ture) != len(y_pred):
        raise ValueError("Both arrays must be equal legth")

    return np.mean(y_true == y_pred)
