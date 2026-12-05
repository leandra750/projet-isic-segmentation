"""Pipelines de segmentation disponibles pour l'évaluation."""

from functools import partial

import numpy as np

from .v0_baseline import post_none, pre_L, seg_otsu
from .segment import seg_otsu_valid
from .postprocess import post_central, post_clean, post_largest, post_not_border


VERSIONS = {
    "V0_otsu_L": {
        "pre": pre_L,
        "seg": seg_otsu,
        "post": post_none,
    },
    # Exemple futur, à activer plus tard :
    # "V1": {"pre": preprocess_v1, "seg": segment_v1, "post": postprocess_v1},

    # --- Versions de N (segmentation et post-traitement) : une seule modification par rapport à V0 ou à la version citée ---
    "V2a_largest":        {"pre": pre_L, "seg": seg_otsu,       "post": post_largest},               # plus grande composante + trous
    "V2b_morpho_clean":   {"pre": pre_L, "seg": seg_otsu,       "post": post_clean},                 # + ouverture/fermeture, rayon 3
    "V2b_r5":             {"pre": pre_L, "seg": seg_otsu,       "post": partial(post_clean, radius=5)},
    "V2b_r9":             {"pre": pre_L, "seg": seg_otsu,       "post": partial(post_clean, radius=9)},
    "V2c_notborder":      {"pre": pre_L, "seg": seg_otsu,       "post": post_not_border},            # rejetée
    "V3d_valid":          {"pre": pre_L, "seg": seg_otsu_valid, "post": post_none},                  # rejetée
    "V4_valid_notborder": {"pre": pre_L, "seg": seg_otsu_valid, "post": post_not_border},            # rejetée
    "V5_central":         {"pre": pre_L, "seg": seg_otsu,       "post": post_central},               # RETENUE (meilleure version classique)
}


def run_version(name, image_rgb):
    """Applique une version à une image RGB et renvoie un masque booléen."""
    if name not in VERSIONS:
        raise KeyError(f"Version inconnue : {name}")

    version = VERSIONS[name]

    # Une version complète reçoit directement l'image RGB.
    if "full" in version:
        masque = version["full"](image_rgb)
    else:
        img2d = version["pre"](image_rgb)
        masque = version["seg"](img2d)
        masque = version["post"](masque)

    # L'évaluateur ne nettoie jamais la prédiction.
    return np.asarray(masque, dtype=bool)
