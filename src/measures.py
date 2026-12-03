"""Calcule des mesures de taille et de forme à partir d'un masque binaire."""

import cv2
import numpy as np
from skimage import measure

# Liste des mesures de taille et de forme calculées pour chaque masque.
NOMS_MESURES = (
    "area",
    "perimeter",
    "perimeter_crofton",
    "circularity",
    "circularity_crofton",
    "solidity",
    "eccentricity",
    "asymmetry",
    "border_irregularity",
    "n_components",
)

AIRE_MIN_PIXELS = 30


def _mesures_vides(n_components=0):
    """Valeurs renvoyées quand le masque est vide (aucun pixel actif)."""
    resultat = {nom: float("nan") for nom in NOMS_MESURES}
    resultat["area"] = 0.0
    resultat["n_components"] = float(n_components)
    return resultat


def _mesures_trop_petites(aire_pixels, n_components):
    """Valeurs renvoyées quand le masque est trop petit pour des mesures fiables."""
    resultat = {nom: float("nan") for nom in NOMS_MESURES}
    resultat["area"] = float(aire_pixels)
    resultat["n_components"] = float(n_components)
    return resultat


def _circularite(aire, perimetre):
    """Calcule la circularité, théoriquement égale à 1 pour un cercle
    et inférieure à 1 pour les autres formes.
    """
    if perimetre is None or not np.isfinite(perimetre) or perimetre <= 0.0:
        return float("nan")
    return float(4.0 * np.pi * aire / (perimetre * perimetre))


def _irregularite_bord(masque_uint8):
    """Évalue l'irrégularité du contour par rapport à son enveloppe convexe.

    Sur grille discrète, une forme lisse vaut environ 1,05 ; une valeur plus
    élevée traduit une plus grande irrégularité.
    """
    contours, _ = cv2.findContours(
        masque_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return float("nan")

    ratios = []
    for contour in contours:
        perimetre_contour = float(cv2.arcLength(contour, True))
        if perimetre_contour <= 0.0:
            continue
        enveloppe = cv2.convexHull(contour)
        perimetre_enveloppe = float(cv2.arcLength(enveloppe, True))
        if np.isfinite(perimetre_enveloppe) and perimetre_enveloppe > 0.0:
            ratios.append(perimetre_contour / perimetre_enveloppe)

    if not ratios:
        return float("nan")
    return float(np.mean(ratios))


def _asymetrie(masque_bool, masque_uint8):
    """Évalue l'asymétrie de la forme après alignement sur son axe principal.

    Une valeur proche de 0 indique une forme symétrique ; une valeur plus
    élevée indique une asymétrie plus importante.
    """
    ys, xs = np.nonzero(masque_bool)
    if xs.size < 2:
        return float("nan")

    # Calcul du centroïde de la forme.
    cx = float(xs.mean())
    cy = float(ys.mean())

    # Détermination de l'axe principal par analyse en composantes principales (ACP).
    centres = np.vstack([xs - cx, ys - cy])
    covariance = np.cov(centres)
    if not np.all(np.isfinite(covariance)):
        return float("nan")

    valeurs_propres, vecteurs_propres = np.linalg.eigh(covariance)
    axe_principal = vecteurs_propres[:, int(np.argmax(valeurs_propres))]
    angle_deg = float(np.degrees(np.arctan2(axe_principal[1], axe_principal[0])))

    # Création d'un canevas assez grand pour éviter
    # toute troncature de la forme pendant la rotation.
    cote = int(np.ceil(np.hypot(*masque_bool.shape))) | 1
    centre_canevas = (cote - 1) * 0.5

    matrice_rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    matrice_rot[0, 2] += centre_canevas - cx
    matrice_rot[1, 2] += centre_canevas - cy

    aligne_flou = cv2.warpAffine(
        masque_uint8.astype(np.float32),
        matrice_rot,
        (cote, cote),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )
    aligne = aligne_flou > 0.5
    if not np.any(aligne):
        return float("nan")

    ecarts = []
    for miroir in (np.fliplr(aligne), np.flipud(aligne)):
        union = int(np.count_nonzero(aligne | miroir))
        if union == 0:
            continue
        intersection = int(np.count_nonzero(aligne & miroir))
        ecarts.append(1.0 - (intersection / union))

    if not ecarts:
        return float("nan")
    return float(np.mean(ecarts))


def shape_measures(masque):
    """Calcule les mesures de taille et de forme d'un masque binaire 2D."""
    masque_bool = np.asarray(masque, dtype=bool)
    if masque_bool.ndim != 2:
        raise ValueError("Le masque doit être un tableau 2D.")

    aire_pixels = int(np.count_nonzero(masque_bool))
    if aire_pixels == 0:
        return _mesures_vides(n_components=0)

    _, n_components = measure.label(masque_bool, connectivity=2, return_num=True)

    if aire_pixels < AIRE_MIN_PIXELS:
        return _mesures_trop_petites(aire_pixels=aire_pixels, n_components=n_components)

    masque_uint8 = masque_bool.astype(np.uint8)

    region = measure.regionprops(masque_uint8)[0]
    aire = float(aire_pixels)
    perimetre = float(region.perimeter)
    perimetre_crofton = float(region.perimeter_crofton)

    return {
        "area": aire,
        "perimeter": perimetre,
        "perimeter_crofton": perimetre_crofton,
        "circularity": _circularite(aire, perimetre),
        "circularity_crofton": _circularite(aire, perimetre_crofton),
        "solidity": float(region.solidity),
        "eccentricity": float(region.eccentricity),
        "asymmetry": _asymetrie(masque_bool, masque_uint8),
        "border_irregularity": _irregularite_bord(masque_uint8),
        "n_components": float(n_components),
    }


def compute_measures(masque):
    """Point d'entrée appelé par run_all.py."""
    return shape_measures(masque)
