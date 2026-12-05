"""Segmentation (responsable : N). Entree : image 2D uint8. Sortie : masque bool (lesion = True)."""
import cv2
import numpy as np


def seg_otsu(gray):
    """V0 : seuil d'Otsu ; la lesion est plus sombre que la peau."""
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray <= t


def seg_otsu_valid(gray, valid_min=25):
    """Otsu calcule UNIQUEMENT sur le champ utile : on ignore les coins noirs du dermatoscope.
    valid_min = 25 est un choix a regler sur les images 'train'."""
    valid = gray > valid_min
    if valid.sum() < 100:
        valid = np.ones_like(valid)
    t, _ = cv2.threshold(gray[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (gray <= t) & valid
