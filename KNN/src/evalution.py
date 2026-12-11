
import numpy as np


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("Both arrays must have equal length")

    labels = np.unique(np.concatenate((y_true, y_pred)))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    for i in range(len(y_true)):
        actual_index = np.where(labels == y_true[i])[0][0]
        predicted_index = np.where(labels == y_pred[i])[0][0]

        matrix[actual_index, predicted_index] += 1

    return matrix


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("Both arrays must have equal length")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty arrays")

    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, positive_label):
    matrix = confusion_matrix(y_true, y_pred)
    labels = np.unique(np.concatenate((y_true, y_pred)))

    index = np.where(labels == positive_label)[0][0]

    true_positive = matrix[index, index]
    false_positive = np.sum(matrix[:, index]) - true_positive

    denominator = true_positive + false_positive

    return true_positive / denominator if denominator else 0.0


def recall_score(y_true, y_pred, positive_label):
    matrix = confusion_matrix(y_true, y_pred)
    labels = np.unique(np.concatenate((y_true, y_pred)))

    index = np.where(labels == positive_label)[0][0]

    true_positive = matrix[index, index]
    false_negative = np.sum(matrix[index, :]) - true_positive

    denominator = true_positive + false_negative

    return true_positive / denominator if denominator else 0.0


def f1_score(y_true, y_pred, positive_label):
    precision = precision_score(y_true, y_pred, positive_label)
    recall = recall_score(y_true, y_pred, positive_label)

    denominator = precision + recall

    return (2 * precision * recall / denominator) if denominator else 0.0
