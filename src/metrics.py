"""Métriques d'évaluation de la segmentation (Dice et IoU)."""

import numpy as np


def _masques(pred, ref):
    """Convertit deux masques en booléen et vérifie leur forme."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValueError("Les masques doivent être des tableaux 2D.")
    if pred.shape != ref.shape:
        raise ValueError("Les masques doivent avoir la même forme.")
    return pred, ref


def dice(pred, ref):
    """Calcule le Dice entre deux masques ; 1.0 si les deux sont vides."""
    pred, ref = _masques(pred, ref)
    intersection = np.count_nonzero(pred & ref)
    total = np.count_nonzero(pred) + np.count_nonzero(ref)
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def iou(pred, ref):
    """Calcule l'IoU entre deux masques ; 1.0 si les deux sont vides."""
    pred, ref = _masques(pred, ref)
    intersection = np.count_nonzero(pred & ref)
    union = np.count_nonzero(pred | ref)
    if union == 0:
        return 1.0
    return float(intersection / union)


def scores(pred, ref):
    """Renvoie le Dice et l'IoU sous forme de dictionnaire."""
    return {"dice": dice(pred, ref), "iou": iou(pred, ref)}
