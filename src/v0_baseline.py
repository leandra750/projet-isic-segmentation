"""V0 de référence écrite par L pour ne dépendre de personne. Les améliorations de P et N sont dans leurs propres fichiers."""

import cv2
import numpy as np


def pre_L(image_rgb):
    """Convertit une image RGB en canal L de l'espace Lab, en uint8 2D."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    return np.ascontiguousarray(lab[:, :, 0], dtype=np.uint8)


def seg_otsu(img2d):
    """Segmente les zones sombres avec le seuil d'Otsu et renvoie un booléen."""
    _, masque = cv2.threshold(
        img2d, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    return masque.astype(bool)


def post_none(mask):
    """Renvoie le masque inchangé."""
    return mask
