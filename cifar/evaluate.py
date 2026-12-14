"""Test kümesi raporu: karışıklık matrisi, sınıf bazlı ölçüler, hata örnekleri."""

import numpy as np

from .config import CLASSES


def report(probabilities, labels, examples_per_cell=12):
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)

    per_class = []
    for i, name in enumerate(CLASSES):
        hit = matrix[i, i]
        precision = hit / max(matrix[:, i].sum(), 1)
        recall = hit / max(matrix[i].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class.append({
            "name": name,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(matrix[i].sum()),
        })

    # Her hücre için modelin en emin olduğu test görüntüleri.
    ranked = np.argsort(-confidence)
    examples = {}
    for index in ranked:
        key = f"{labels[index]}-{predicted[index]}"
        bucket = examples.setdefault(key, [])
        if len(bucket) < examples_per_cell:
            bucket.append([int(index), round(float(confidence[index]), 4)])

    return {
        "accuracy": float((predicted == labels).mean()),
        "test_size": int(len(labels)),
        "confusion": matrix.tolist(),
        "per_class": per_class,
        "examples": examples,
    }
