"""Pipelines de segmentation disponibles pour l'évaluation."""

import numpy as np

from .v0_baseline import post_none, pre_L, seg_otsu


VERSIONS = {
    "V0_otsu_L": {
        "pre": pre_L,
        "seg": seg_otsu,
        "post": post_none,
    },
    # Exemple futur, à activer plus tard :
    # "V1": {"pre": preprocess_v1, "seg": segment_v1, "post": postprocess_v1},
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
